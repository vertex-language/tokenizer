// Unigram (Viterbi DP), WordPiece (##), WordLevel, and Unicode normalization tests.
package tokenizer_tests

import "tokenizer"
import { Tokenizer, EncodeOptions } from "tokenizer"

@test
func unigramViterbiPicksGloballyOptimalSplit() {
    // "abcd":
    //   Greedy longest-first from left would pick "abc" (-5.0) + "d" (-5.0) = -10.0
    //   Viterbi DP must pick "ab" (-1.0) + "cd" (-1.0) = -2.0!
    let j = "{
  \"version\": \"1.0\",
  \"normalizer\": null,
  \"pre_tokenizer\": null,
  \"decoder\": {\"type\": \"Metaspace\", \"replacement\": \"▁\", \"prepend_scheme\": \"never\"},
  \"model\": {
    \"type\": \"Unigram\",
    \"unk_id\": 0,
    \"vocab\": [
      [\"<unk>\", 0.0],
      [\"a\", -4.0],
      [\"b\", -4.0],
      [\"c\", -4.0],
      [\"d\", -4.0],
      [\"ab\", -1.0],
      [\"cd\", -1.0],
      [\"abc\", -5.0]
    ]
  }
}"
    let tok = Tokenizer.fromJson(j).unwrap()
    let enc = tok.encode("abcd").unwrap()
    assertEq(enc.len(), 2)
    assertEq(enc.ids()[0], 5) // "ab"
    assertEq(enc.ids()[1], 6) // "cd"
    assertEq(tok.decode(enc.ids(), true).unwrap().asStr(), "abcd")

    // Unknown characters fuse into single <unk> (0)
    let unkEnc = tok.encode("xyz").unwrap()
    assertEq(unkEnc.len(), 1)
    assertEq(unkEnc.ids()[0], 0)
}

@test
func bertWordPiecePipelineAndPairEncoding() {
    let j = "{
  \"version\": \"1.0\",
  \"added_tokens\": [
    {\"id\": 0, \"content\": \"[PAD]\", \"special\": true},
    {\"id\": 1, \"content\": \"[UNK]\", \"special\": true},
    {\"id\": 2, \"content\": \"[CLS]\", \"special\": true},
    {\"id\": 3, \"content\": \"[SEP]\", \"special\": true}
  ],
  \"normalizer\": {
    \"type\": \"BertNormalizer\",
    \"clean_text\": true,
    \"handle_chinese_chars\": true,
    \"strip_accents\": true,
    \"lowercase\": true
  },
  \"pre_tokenizer\": {\"type\": \"BertPreTokenizer\"},
  \"post_processor\": {
    \"type\": \"BertProcessing\",
    \"cls\": [\"[CLS]\", 2],
    \"sep\": [\"[SEP]\", 3]
  },
  \"decoder\": {\"type\": \"WordPiece\", \"prefix\": \"##\", \"cleanup\": true},
  \"model\": {
    \"type\": \"WordPiece\",
    \"unk_token\": \"[UNK]\",
    \"continuing_subword_prefix\": \"##\",
    \"max_input_chars_per_word\": 12,
    \"vocab\": {
      \"[PAD]\": 0,
      \"[UNK]\": 1,
      \"[CLS]\": 2,
      \"[SEP]\": 3,
      \"cafe\": 4,
      \"play\": 5,
      \"##ing\": 6,
      \"!\": 7,
      \"中\": 8,
      \"文\": 9
    }
  }
}"
    let tok = Tokenizer.fromJson(j).unwrap()
    // "CAFÉ playing! 中文" -> lowercase + strip accents + CJK spacing -> [CLS] cafe play ##ing ! 中 文 [SEP]
    let enc = tok.encode("CAFÉ playing! 中文").unwrap()
    assertEq(enc.len(), 8)
    assertEq(enc.ids()[0], 2) // [CLS]
    assertEq(enc.ids()[1], 4) // cafe
    assertEq(enc.ids()[2], 5) // play
    assertEq(enc.ids()[3], 6) // ##ing
    assertEq(enc.ids()[4], 7) // !
    assertEq(enc.ids()[5], 8) // 中
    assertEq(enc.ids()[6], 9) // 文
    assertEq(enc.ids()[7], 3) // [SEP]
    assertEq(tok.decode(enc.ids(), true).unwrap().asStr(), "cafe playing! 中 文")

    // Pair encoding assigns type_id = 0 to A and type_id = 1 to B
    let opts = EncodeOptions.new()
    let pair = tok.encodePair("cafe", "playing", &opts).unwrap()
    // [CLS](0) cafe(0) [SEP](0) play(1) ##ing(1) [SEP](1)
    assertEq(pair.len(), 6)
    assertEq(pair.typeIds()[0], 0)
    assertEq(pair.typeIds()[1], 0)
    assertEq(pair.typeIds()[2], 0)
    assertEq(pair.typeIds()[3], 1)
    assertEq(pair.typeIds()[4], 1)
    assertEq(pair.typeIds()[5], 1)

    // Exceeding max_input_chars_per_word -> [UNK]
    let longOpts = EncodeOptions.new().withAddSpecialTokens(false)
    let longEnc = tok.encodeWith("supercalifragilistic", &longOpts).unwrap()
    assertEq(longEnc.len(), 1)
    assertEq(longEnc.ids()[0], 1)
}

@test
func wordLevelAndUnicodeNfcNfkcNormalizers() {
    // NFC composes decomposed "e\u{0301}" into precomposed "é"
    let jNfc = "{
  \"version\": \"1.0\",
  \"normalizer\": {\"type\": \"NFC\"},
  \"pre_tokenizer\": {\"type\": \"WhitespaceSplit\"},
  \"model\": {
    \"type\": \"WordLevel\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {\"<unk>\": 0, \"café\": 1, \"한글\": 2}
  }
}"
    let tokNfc = Tokenizer.fromJson(jNfc).unwrap()
    // Decomposed "cafe\u{0301}" + decomposed Hangul Jamo for "한글" (\u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF})
    let enc = tokNfc.encode("cafe\u{0301} \u{1112}\u{1161}\u{11AB}\u{1100}\u{1173}\u{11AF} unknown").unwrap()
    assertEq(enc.len(), 3)
    assertEq(enc.ids()[0], 1)
    assertEq(enc.ids()[1], 2)
    assertEq(enc.ids()[2], 0)

    // NFKC maps compatibility superscript "²" -> "2" and fullwidth "Ａ" -> "A"
    let jNfkc = "{
  \"version\": \"1.0\",
  \"normalizer\": {\"type\": \"NFKC\"},
  \"pre_tokenizer\": {\"type\": \"WhitespaceSplit\"},
  \"model\": {
    \"type\": \"WordLevel\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {\"<unk>\": 0, \"A2\": 1}
  }
}"
    let tokNfkc = Tokenizer.fromJson(jNfkc).unwrap()
    let enc2 = tokNfkc.encode("\u{FF21}\u{00B2}").unwrap()
    assertEq(enc2.len(), 1)
    assertEq(enc2.ids()[0], 1)
}
