// Streaming UTF-8 detokenization tests across ByteLevel BPE, <0xNN> ByteFallback,
// Tiktoken RawBytes, Metaspace leading-space rules, and error handling.
package tokenizer_tests

import "tokenizer"
import { Tokenizer, ErrorKind } from "tokenizer"

@test
func streamDecodeSplitMultiByteUtf8ByteLevelAndTiktoken() {
    // 1. Byte-level BPE: "é" (2B), "中" (3B), "🚀" (4B) split into single-byte tokens!
    let bpeTok = Tokenizer.fromJson(buildByteLevelJson(false).asStr()).unwrap()
    let sample = "Hello é 中 🚀 world"
    let ids = bpeTok.encodeIds(sample).unwrap()

    var stream = bpeTok.decodeStream(true)
    var assembled = String.new()
    var sawNoneWhileBuffering = false
    var i: uint = 0
    while i < ids.len() {
        match stream.step(ids[i]).unwrap() {
            Some(chunk) => {
                // Must NEVER emit U+FFFD replacement char mid-character!
                for ch in chunk.chars() {
                    assert(ch != '\u{FFFD}')
                }
                assembled.pushStr(chunk.asStr())
            }
            None => {
                sawNoneWhileBuffering = true
            }
        }
        i += 1
    }
    let tail = stream.flush()
    assembled.pushStr(tail.asStr())

    assert(sawNoneWhileBuffering)
    assertEq(assembled.asStr(), sample)
    assertEq(assembled.asStr(), bpeTok.decode(ids.asSlice(), true).unwrap().asStr())

    // 2. Tiktoken raw-byte streaming parity
    let tkTok = Tokenizer.fromTiktoken(buildMiniTiktoken().asStr(), tokenizer.TiktokenPreset.O200kBase).unwrap()
    let tkIds = tkTok.encodeIds(sample).unwrap()
    var tkStream = tkTok.decodeStream(true)
    var tkOut = String.new()
    var j: uint = 0
    while j < tkIds.len() {
        if let Some(chunk) = tkStream.step(tkIds[j]).unwrap() {
            for ch in chunk.chars() {
                assert(ch != '\u{FFFD}')
            }
            tkOut.pushStr(chunk.asStr())
        }
        j += 1
    }
    tkOut.pushStr(tkStream.flush().asStr())
    assertEq(tkOut.asStr(), sample)
}

@test
func streamDecodeTruncatedBytesAndUnknownIdError() {
    let tok = Tokenizer.fromJson(buildByteLevelJson(false).asStr()).unwrap()

    // Feed only the first 2 bytes of 🚀 (0xF0 = id 240, 0x9F = id 159), then flush()
    var stream = tok.decodeStream(true)
    assert(stream.step(240).unwrap().isNone())
    assert(stream.step(159).unwrap().isNone())
    let flushed = stream.flush()
    assert(!flushed.isEmpty()) // Lossily emits U+FFFD on flush

    // Out-of-range ID returns UnknownTokenId on both decode and stream.step
    assertEq(tok.decode(&[999999], true).unwrapErr().kind(), ErrorKind.UnknownTokenId)
    assertEq(stream.step(999999).unwrapErr().kind(), ErrorKind.UnknownTokenId)
}

@test
func streamDecodeMetaspaceLeadingSpaceAndByteFallback() {
    // SentencePiece Metaspace + <0xNN> ByteFallback streaming:
    // First token "▁hello" strips leading space -> "hello"
    // Second token "▁world" keeps leading space -> " world"
    // Split 4-byte emoji <0xF0><0x9F><0x9A><0x80> buffers cleanly without U+FFFD!
    var v = String.from("\"<unk>\":0,\"<s>\":1,\"▁hello\":2,\"▁world\":3,\"▁\":4")
    let hex: &[uint8] = b"0123456789ABCDEF"
    var b: uint = 0
    while b < 256 {
        let hi = hex[b >> 4] as char
        let lo = hex[b & 0x0F] as char
        let id = 5 + b
        v.pushStr(format(",\"<0x{hi}{lo}>\":{id}").asStr())
        b += 1
    }
    let j = format("{{
  \"version\": \"1.0\",
  \"added_tokens\": [{{\"id\": 1, \"content\": \"<s>\", \"special\": true}}],
  \"decoder\": {{\"type\": \"Sequence\", \"decoders\": [
    {{\"type\": \"ByteFallback\"}},
    {{\"type\": \"Metaspace\", \"replacement\": \"▁\", \"prepend_scheme\": \"always\"}}
  ]}},
  \"model\": {{
    \"type\": \"WordLevel\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {{{v}}}
  }}
}}")
    let tok = Tokenizer.fromJson(j.asStr()).unwrap()
    // Stream: [<s> (skipped!), ▁hello, ▁world, ▁, <0xF0>, <0x9F>, <0x9A>, <0x80>]
    let seq: [uint32; 8] = [1, 2, 3, 4, 5 + 0xF0, 5 + 0x9F, 5 + 0x9A, 5 + 0x80]
    var stream = tok.decodeStream(true)
    var out = String.new()
    var i: uint = 0
    while i < seq.len() {
        if let Some(chunk) = stream.step(seq[i]).unwrap() {
            for ch in chunk.chars() {
                assert(ch != '\u{FFFD}')
            }
            out.pushStr(chunk.asStr())
        }
        i += 1
    }
    out.pushStr(stream.flush().asStr())
    assertEq(out.asStr(), "hello world 🚀")
    assertEq(out.asStr(), tok.decode(&seq[..], true).unwrap().asStr())
}
