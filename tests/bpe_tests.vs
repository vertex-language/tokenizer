// BPE tests: Byte-level BPE (string & tuple merges), SentencePiece BPE with byte fallback,
// ignore_merges, and 50 KB near-linear stress test.
package tokenizer_tests

import "tokenizer"
import { Tokenizer, EncodeOptions } from "tokenizer"

func buildByteLevelJson(tupleMerges: bool) -> string {
    // Minimal complete Byte-Level BPE vocab covering ASCII bytes + common merges + UTF-8 bytes of 🚀 (F0 9F 9A 80)
    // GPT-2 byte map:
    //   ' ' (0x20) -> Ġ (U+0120)
    //   '\n' (0x0A) -> Ċ (U+010A)
    //   0xF0 -> ð, 0x9F -> Ÿ (U+0178? no: 159 -> 256+33+(159-127)=321 = Ł), 0x9A -> 316 = ļ, 0x80 -> 290 = Ģ
    // Let's include all 256 single-byte GPT-2 chars cleanly via helper!
    var vocabEntries = String.new()
    var b: uint = 0
    while b < 256 {
        let ch = gpt2ByteChar(b as uint8)
        let esc = jsonEscapeChar(ch)
        if b > 0 { vocabEntries.push(',') }
        vocabEntries.pushStr(format("\"{esc}\":{b}").asStr())
        b += 1
    }
    // Merged tokens starting at 256:
    vocabEntries.pushStr(",\"He\":256,\"ll\":257,\"Hell\":258,\"Hello\":259,\"Ġw\":260,\"Ġwo\":261,\"Ġwor\":262,\"Ġworl\":263,\"Ġworld\":264,\"ĠĠ\":265,\"aa\":266,\"aaaa\":267,\"aaaaaaaa\":268,\"<|begin_of_text|>\":269,\"<|eot_id|>\":270")

    let merges = if tupleMerges {
        "[\"H\",\"e\"],[\"l\",\"l\"],[\"He\",\"ll\"],[\"Hell\",\"o\"],[\"Ġ\",\"w\"],[\"Ġw\",\"o\"],[\"Ġwo\",\"r\"],[\"Ġwor\",\"l\"],[\"Ġworl\",\"d\"],[\"Ġ\",\"Ġ\"],[\"a\",\"a\"],[\"aa\",\"aa\"],[\"aaaa\",\"aaaa\"]"
    } else {
        "\"H e\",\"l l\",\"He ll\",\"Hell o\",\"Ġ w\",\"Ġw o\",\"Ġwo r\",\"Ġwor l\",\"Ġworl d\",\"Ġ Ġ\",\"a a\",\"aa aa\",\"aaaa aaaa\""
    }

    format("{{
  \"version\": \"1.0\",
  \"added_tokens\": [
    {{\"id\": 269, \"content\": \"<|begin_of_text|>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true}},
    {{\"id\": 270, \"content\": \"<|eot_id|>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true}}
  ],
  \"normalizer\": null,
  \"pre_tokenizer\": {{
    \"type\": \"Sequence\",
    \"pretokenizers\": [
      {{
        \"type\": \"Split\",
        \"pattern\": {{\"Regex\": \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{{L}}\\\\p{{N}}]?+\\\\p{{L}}+|\\\\p{{N}}{{1,3}}| ?[^\\\\s\\\\p{{L}}\\\\p{{N}}]++[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}},
        \"behavior\": \"Isolated\",
        \"invert\": false
      }},
      {{
        \"type\": \"ByteLevel\",
        \"add_prefix_space\": false,
        \"trim_offsets\": true,
        \"use_regex\": false
      }}
    ]
  }},
  \"post_processor\": null,
  \"decoder\": {{\"type\": \"ByteLevel\"}},
  \"model\": {{
    \"type\": \"BPE\",
    \"vocab\": {{{vocabEntries}}},
    \"merges\": [{merges}]
  }}
}}")
}

func gpt2ByteChar(b: uint8) -> char {
    if (b >= 33 && b <= 126) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE) {
        return char.fromU32(b as uint32).unwrap()
    }
    let off: uint32 = if b < 33 { b as uint32 } else if b <= 160 { 33 + (b as uint32 - 127) } else { 67 }
    char.fromU32(256 + off).unwrap()
}

func jsonEscapeChar(ch: char) -> string {
    if ch == '"' { return String.from("\\\"") }
    if ch == '\\' { return String.from("\\\\") }
    var s = String.withCapacity(4)
    s.push(ch)
    s
}

@test
func byteLevelBpeStringAndTupleMergesRoundTrip() {
    let tokStr = Tokenizer.fromJson(buildByteLevelJson(false).asStr()).unwrap()
    let tokTup = Tokenizer.fromJson(buildByteLevelJson(true).asStr()).unwrap()

    let sample = "Hello, world!   🚀 日本語"
    let e1 = tokStr.encode(sample).unwrap()
    let e2 = tokTup.encode(sample).unwrap()

    assertEq(e1.len(), e2.len())
    var i: uint = 0
    while i < e1.len() {
        assertEq(e1.ids()[i], e2.ids()[i])
        i += 1
    }
    // First token must be merged "Hello" (259)
    assertEq(e1.ids()[0], 259)
    // " world" must be merged "Ġworld" (264)
    assertEq(e1.ids()[2], 264)
    // Lossless round-trip including 4-byte emoji and CJK
    assertEq(tokStr.decode(e1.ids(), true).unwrap().asStr(), sample)
    assertEq(tokTup.decode(e2.ids(), true).unwrap().asStr(), sample)
}

@test
func sentencePieceBpeWithByteFallbackRoundTrip() {
    // Build vocab with <unk>, 256 <0xNN> byte tokens, ▁, a, b, c, ▁a, ▁ab, ▁abc
    var v = String.from("\"<unk>\":0,\"▁\":1,\"a\":2,\"b\":3,\"c\":4,\"▁a\":5,\"▁ab\":6,\"▁abc\":7")
    let hex: &[uint8] = b"0123456789ABCDEF"
    var b: uint = 0
    while b < 256 {
        let hi = hex[b >> 4] as char
        let lo = hex[b & 0x0F] as char
        let id = 8 + b
        v.pushStr(format(",\"<0x{hi}{lo}>\":{id}").asStr())
        b += 1
    }
    let j = format("{{
  \"version\": \"1.0\",
  \"normalizer\": {{\"type\": \"Sequence\", \"normalizers\": [
    {{\"type\": \"Prepend\", \"prepend\": \"▁\"}},
    {{\"type\": \"Replace\", \"pattern\": {{\"String\": \" \"}}, \"content\": \"▁\"}}
  ]}},
  \"pre_tokenizer\": null,
  \"decoder\": {{\"type\": \"Sequence\", \"decoders\": [
    {{\"type\": \"ByteFallback\"}},
    {{\"type\": \"Replace\", \"pattern\": {{\"String\": \"▁\"}}, \"content\": \" \"}},
    {{\"type\": \"Fuse\"}},
    {{\"type\": \"Strip\", \"content\": \" \", \"start\": 1, \"stop\": 0}}
  ]}},
  \"model\": {{
    \"type\": \"BPE\",
    \"unk_token\": \"<unk>\",
    \"byte_fallback\": true,
    \"vocab\": {{{v}}},
    \"merges\": [\"▁ a\", \"▁a b\", \"▁ab c\"]
  }}
}}")
    let tok = Tokenizer.fromJson(j.asStr()).unwrap()
    let enc = tok.encode("abc 🚀").unwrap()
    // "▁abc" -> 7, "▁" -> 1, "🚀" -> 4 byte fallback tokens (<0xF0>,<0x9F>,<0x9A>,<0x80>)
    assertEq(enc.ids()[0], 7)
    assertEq(enc.ids()[1], 1)
    assertEq(enc.len(), 6)
    assertEq(tok.decode(enc.ids(), true).unwrap().asStr(), "abc 🚀")
}

@test
func bpe50KbPathologicalInputFast() {
    let tok = Tokenizer.fromJson(buildByteLevelJson(false).asStr()).unwrap()
    // 50,000 'a's in one unsplit word -> merges down to 6,250 "aaaaaaaa" (268) tokens via O(k log k) heap+DLL
    var big = String.withCapacity(50000)
    var i: uint = 0
    while i < 50000 {
        big.push('a')
        i += 1
    }
    let ids = tok.encodeIds(big.asStr()).unwrap()
    assertEq(ids.len(), 6250)
    assertEq(ids[0], 268)
    assertEq(ids[6249], 268)
}
