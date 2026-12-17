// HF tokenizer.json + tokenizer_config.json tests: added tokens (lstrip/rstrip/single_word),
// parseSpecialTokens=false security isolation, TemplateProcessing, truncation, padding, batching.
package tokenizer_tests

import "env"
import "fs"
import "process"
import "tokenizer"
import { Tokenizer, EncodeOptions, TruncationParams, TruncationDirection, PaddingParams, PaddingDirection } from "tokenizer"

@test
func hfConfigChatTemplateSpecialsAndSafetyIsolation() {
    let tokJson = "{
  \"version\": \"1.0\",
  \"added_tokens\": [
    {\"id\": 10, \"content\": \"<|begin_of_text|>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true},
    {\"id\": 11, \"content\": \"<|eot_id|>\", \"single_word\": false, \"lstrip\": false, \"rstrip\": false, \"normalized\": false, \"special\": true},
    {\"id\": 12, \"content\": \"TAG\", \"single_word\": true, \"lstrip\": true, \"rstrip\": true, \"normalized\": false, \"special\": false}
  ],
  \"normalizer\": null,
  \"pre_tokenizer\": {\"type\": \"WhitespaceSplit\"},
  \"post_processor\": {
    \"type\": \"TemplateProcessing\",
    \"single\": [
      {\"SpecialToken\": {\"id\": \"<|begin_of_text|>\", \"type_id\": 0}},
      {\"Sequence\": {\"id\": \"A\", \"type_id\": 0}}
    ],
    \"pair\": [],
    \"special_tokens\": {
      \"<|begin_of_text|>\": {\"id\": \"<|begin_of_text|>\", \"ids\": [10], \"tokens\": [\"<|begin_of_text|>\"]}
    }
  },
  \"decoder\": {\"type\": \"WordPiece\", \"prefix\": \"##\", \"cleanup\": false},
  \"model\": {
    \"type\": \"WordLevel\",
    \"unk_token\": \"<unk>\",
    \"vocab\": {\"<unk>\": 0, \"hello\": 1, \"world\": 2, \"TAGGED\": 3, \"<|eot_id|>\": 11}
  }
}"
    let cfgJson = "{
  \"bos_token\": {\"content\": \"<|begin_of_text|>\"},
  \"eos_token\": \"<|eot_id|>\",
  \"chat_template\": \"{% for m in messages %}{{ m.content }}{% endfor %}\"
}"

    // Write both into a temp directory and load via Tokenizer.fromDirBlocking
    let dir = env.tempDir().join(format("vertex-tok-hf-{}", process.id()).asStr())
    fs.createDirAllBlocking(dir.asStr()).unwrap()
    let tokPath = dir.join("tokenizer.json")
    let cfgPath = dir.join("tokenizer_config.json")
    fs.writeBytesBlocking(tokPath.asStr(), tokJson.asBytes()).unwrap()
    fs.writeBytesBlocking(cfgPath.asStr(), cfgJson.asBytes()).unwrap()

    let tok = Tokenizer.fromDirBlocking(dir.asStr()).unwrap()
    assertEq(tok.bosId().unwrap(), 10)
    assertEq(tok.eosId().unwrap(), 11)
    assertEq(tok.chatTemplate().unwrap(), "{% for m in messages %}{{ m.content }}{% endfor %}")

    // single_word + lstrip/rstrip: "hello   TAG   world" matches TAG (12), while "TAGGED" matches vocab 3
    let e1 = tok.encode("hello   TAG   world TAGGED <|eot_id|>").unwrap()
    // [10 (BOS), 1 (hello), 12 (TAG), 2 (world), 3 (TAGGED), 11 (<|eot_id|>)]
    assertEq(e1.len(), 6)
    assertEq(e1.ids()[0], 10)
    assertEq(e1.ids()[1], 1)
    assertEq(e1.ids()[2], 12)
    assertEq(e1.ids()[3], 2)
    assertEq(e1.ids()[4], 3)
    assertEq(e1.ids()[5], 11)

    // With parseSpecialTokens = false & addSpecialTokens = false, injected special tokens are NOT split as added tokens
    let safeOpts = EncodeOptions.new()
        .withAddSpecialTokens(false)
        .withParseSpecialTokens(false)
        .withReturnOffsets(true)
    let eSafe = tok.encodeWith("hello<|eot_id|>world", &safeOpts).unwrap()
    // Treated as single word "hello<|eot_id|>world" -> <unk> (0) instead of splitting out 11!
    assertEq(eSafe.len(), 1)
    assertEq(eSafe.ids()[0], 0)
    assertEq(eSafe.offsets().len(), 1)
    assertEq(eSafe.offsets()[0].0, 0)
    assertEq(eSafe.offsets()[0].1, 20)

    // Truncation (right & left) + Batch padding (right & left)
    let truncLeft = EncodeOptions.new()
        .withAddSpecialTokens(false)
        .withTruncation(TruncationParams.new(2).withDirection(TruncationDirection.Left))
    let tl = tok.encodeWith("hello world TAGGED", &truncLeft).unwrap()
    assertEq(tl.len(), 2)
    assertEq(tl.ids()[0], 2)
    assertEq(tl.ids()[1], 3)

    let batchOpts = EncodeOptions.new()
        .withAddSpecialTokens(false)
        .withPadding(PaddingParams.new(0, "<unk>").withDirection(PaddingDirection.Left))
    let batch = tok.encodeBatch(&["hello", "hello world TAGGED"], &batchOpts).unwrap()
    assertEq(batch.len(), 2)
    assertEq(batch[0].len(), 3)
    assertEq(batch[0].ids()[0], 0)
    assertEq(batch[0].ids()[1], 0)
    assertEq(batch[0].ids()[2], 1)
    assertEq(batch[0].attentionMask()[0], 0)
    assertEq(batch[0].attentionMask()[2], 1)
    assertEq(batch[1].len(), 3)

    let _ = fs.removeFileBlocking(tokPath.asStr())
    let _ = fs.removeFileBlocking(cfgPath.asStr())
    let _ = fs.removeDirBlocking(dir.asStr())
}
