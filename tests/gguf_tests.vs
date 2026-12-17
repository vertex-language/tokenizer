// GGUF embedded tokenizer tests: GPT-2/Llama3 BPE parity with HF JSON,
// score-driven SentencePiece BPE (llama/gemma), Unigram (t5), WordPiece (bert),
// CONTROL vs USER_DEFINED token types, and header-only file loading.
package tokenizer_tests

import "env"
import "fs"
import "process"
import "gguf"
import { WriterBuilder, MetaArray } from "gguf"
import "tokenizer"
import { Tokenizer, GgufLoadOptions, ErrorKind } from "tokenizer"

@test
func ggufGpt2BpeParityWithHfJsonAndControlVsUserDefined() {
    var tokens: Vec<string> = Vec.withCapacity(272)
    var types: Vec<int32> = Vec.withCapacity(272)
    var b: uint = 0
    while b < 256 {
        var s = String.withCapacity(4)
        s.push(gpt2ByteChar(b as uint8))
        tokens.push(s)
        types.push(1) // NORMAL
        b += 1
    }
    let extra = [
        "He", "ll", "Hell", "Hello",
        "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld", "ĠĠ",
        "aa", "aaaa", "aaaaaaaa",
        "<|begin_of_text|>", "<|eot_id|>", "<think>",
    ]
    var ei: uint = 0
    while ei < extra.len() {
        tokens.push(String.from(extra[ei]))
        if ei == 13 || ei == 14 {
            types.push(3) // CONTROL (special = true)
        } else if ei == 15 {
            types.push(4) // USER_DEFINED (special = false)
        } else {
            types.push(1)
        }
        ei += 1
    }

    let merges: Vec<string> = vec[
        String.from("H e"), String.from("l l"), String.from("He ll"), String.from("Hell o"),
        String.from("Ġ w"), String.from("Ġw o"), String.from("Ġwo r"), String.from("Ġwor l"),
        String.from("Ġworl d"), String.from("Ġ Ġ"),
        String.from("a a"), String.from("aa aa"), String.from("aaaa aaaa"),
    ]

    let ggufBytes = WriterBuilder.new()
        .withString("general.architecture", "llama")
        .withString("tokenizer.ggml.model", "gpt2")
        .withString("tokenizer.ggml.pre", "llama3")
        .withArray("tokenizer.ggml.tokens", MetaArray.String(tokens))
        .withArray("tokenizer.ggml.merges", MetaArray.String(merges))
        .withArray("tokenizer.ggml.token_type", MetaArray.Int32(types))
        .withU32("tokenizer.ggml.bos_token_id", 269)
        .withU32("tokenizer.ggml.eos_token_id", 270)
        .withBool("tokenizer.ggml.add_bos_token", false)
        .withString("tokenizer.chat_template", "{{ bos_token }}{{ prompt }}")
        .toBytes()
        .unwrap()

    let header = gguf.readHeader(ggufBytes.asSlice()).unwrap()
    let gTok = Tokenizer.fromGgufHeader(&header).unwrap()
    let hfTok = Tokenizer.fromJson(buildByteLevelJson(false).asStr()).unwrap()

    assertEq(gTok.bosId().unwrap(), 269)
    assertEq(gTok.eosId().unwrap(), 270)
    assertEq(gTok.chatTemplate().unwrap(), "{{ bos_token }}{{ prompt }}")

    // Exact parity between HF JSON and GGUF header!
    let sample = "Hello, world!   🚀 日本語"
    let gIds = gTok.encodeIds(sample).unwrap()
    let hfIds = hfTok.encodeIds(sample).unwrap()
    assertEq(gIds.len(), hfIds.len())
    var i: uint = 0
    while i < gIds.len() {
        assertEq(gIds[i], hfIds[i])
        i += 1
    }
    assertEq(gTok.decode(gIds.asSlice(), true).unwrap().asStr(), sample)

    // CONTROL (270) skipped when skipSpecialTokens = true, USER_DEFINED (271) KEPT!
    let ctrlIds = gTok.encodeIds("<|eot_id|><think>Hello").unwrap()
    assertEq(ctrlIds.len(), 3)
    assertEq(ctrlIds[0], 270)
    assertEq(ctrlIds[1], 271)
    assertEq(ctrlIds[2], 259)
    assert(gTok.isSpecialToken(270))
    assert(!gTok.isSpecialToken(271))
    assertEq(gTok.decode(ctrlIds.asSlice(), true).unwrap().asStr(), "<think>Hello")
    assertEq(gTok.decode(ctrlIds.asSlice(), false).unwrap().asStr(), "<|eot_id|><think>Hello")

    // Verify fromGgufFileBlocking on disk
    let dir = env.tempDir().join(format("vertex-tok-gguf-{}", process.id()).asStr())
    fs.createDirAllBlocking(dir.asStr()).unwrap()
    let p = dir.join("model.gguf")
    fs.writeBytesBlocking(p.asStr(), ggufBytes.asSlice()).unwrap()
    let fileTok = Tokenizer.fromGgufFileBlocking(p.asStr()).unwrap()
    assertEq(fileTok.encodeIds("Hello").unwrap()[0], 259)
    let _ = fs.removeFileBlocking(p.asStr())
    let _ = fs.removeDirBlocking(dir.asStr())
}

@test
func ggufScoreDrivenSentencePieceBpeAndStrictPreCheck() {
    // Score-driven SentencePiece BPE ("llama" model, NO merges array, uses scores + <0xNN> byte fallback)
    var tokens: Vec<string> = vec[
        String.from("<unk>"),
        String.from("<s>"),
        String.from("</s>"),
        String.from("▁"),
        String.from("a"),
        String.from("b"),
        String.from("c"),
        String.from("▁a"),
        String.from("▁ab"),
        String.from("▁abc"),
    ]
    var scores: Vec<float32> = vec[0.0, 0.0, 0.0, -5.0, -4.0, -4.0, -4.0, -3.0, -2.0, -1.0]
    var types: Vec<int32> = vec[2, 3, 3, 1, 1, 1, 1, 1, 1, 1]

    let hex: &[uint8] = b"0123456789ABCDEF"
    var b: uint = 0
    while b < 256 {
        let hi = hex[b >> 4] as char
        let lo = hex[b & 0x0F] as char
        tokens.push(format("<0x{hi}{lo}>"))
        scores.push(-10.0)
        types.push(6) // BYTE
        b += 1
    }

    let bytes = WriterBuilder.new()
        .withString("tokenizer.ggml.model", "llama")
        .withArray("tokenizer.ggml.tokens", MetaArray.String(tokens))
        .withArray("tokenizer.ggml.scores", MetaArray.Float32(scores))
        .withArray("tokenizer.ggml.token_type", MetaArray.Int32(types))
        .withU32("tokenizer.ggml.unknown_token_id", 0)
        .withU32("tokenizer.ggml.bos_token_id", 1)
        .withU32("tokenizer.ggml.eos_token_id", 2)
        .withBool("tokenizer.ggml.add_bos_token", true)
        .withBool("tokenizer.ggml.add_space_prefix", true)
        .toBytes()
        .unwrap()

    let h = gguf.readHeader(bytes.asSlice()).unwrap()
    let tok = Tokenizer.fromGgufHeader(&h).unwrap()
    // "abc 🚀" -> [1 (<s>), 9 (▁abc), 3 (▁), <0xF0>, <0x9F>, <0x9A>, <0x80>]
    let ids = tok.encodeIds("abc 🚀").unwrap()
    assertEq(ids.len(), 7)
    assertEq(ids[0], 1)
    assertEq(ids[1], 9)
    assertEq(ids[2], 3)
    assertEq(tok.decode(ids.asSlice(), true).unwrap().asStr(), "abc 🚀")

    // Strict pre-tokenizer rejects unknown `tokenizer.ggml.pre`
    let badPreBytes = WriterBuilder.new()
        .withString("tokenizer.ggml.model", "gpt2")
        .withString("tokenizer.ggml.pre", "made-up-pre-v99")
        .withArray("tokenizer.ggml.tokens", MetaArray.String(vec[String.from("a")]))
        .toBytes()
        .unwrap()
    let hBad = gguf.readHeader(badPreBytes.asSlice()).unwrap()
    let strict = GgufLoadOptions.new().withStrictPreTokenizer(true)
    assertEq(
        Tokenizer.fromGgufHeaderWith(&hBad, &strict).unwrapErr().kind(),
        ErrorKind.UnsupportedPreTokenizer,
    )
}

@test
func ggufT5UnigramAndBertWordPieceLoaders() {
    // 1. GGUF T5 Unigram
    let t5Tokens: Vec<string> = vec[
        String.from("<unk>"),
        String.from("▁a"),
        String.from("b"),
        String.from("c"),
        String.from("▁ab"),
        String.from("bc"),
    ]
    let t5Scores: Vec<float32> = vec[0.0, -4.0, -4.0, -4.0, -1.0, -5.0]
    let t5Bytes = WriterBuilder.new()
        .withString("tokenizer.ggml.model", "t5")
        .withArray("tokenizer.ggml.tokens", MetaArray.String(t5Tokens))
        .withArray("tokenizer.ggml.scores", MetaArray.Float32(t5Scores))
        .withU32("tokenizer.ggml.unknown_token_id", 0)
        .withBool("tokenizer.ggml.add_bos_token", false)
        .withBool("tokenizer.ggml.add_space_prefix", true)
        .toBytes()
        .unwrap()
    let t5Tok = Tokenizer.fromGgufHeader(&gguf.readHeader(t5Bytes.asSlice()).unwrap()).unwrap()
    let t5Ids = t5Tok.encodeIds("abc").unwrap()
    assertEq(t5Ids.len(), 2)
    assertEq(t5Ids[0], 4) // "▁ab"
    assertEq(t5Ids[1], 3) // "c"
    assertEq(t5Tok.decode(t5Ids.asSlice(), true).unwrap().asStr(), "abc")

    // 2. GGUF BERT WordPiece
    let bertTokens: Vec<string> = vec[
        String.from("[UNK]"),
        String.from("play"),
        String.from("##ing"),
        String.from("cafe"),
    ]
    let bertBytes = WriterBuilder.new()
        .withString("tokenizer.ggml.model", "bert")
        .withArray("tokenizer.ggml.tokens", MetaArray.String(bertTokens))
        .withU32("tokenizer.ggml.unknown_token_id", 0)
        .toBytes()
        .unwrap()
    let bertTok = Tokenizer.fromGgufHeader(&gguf.readHeader(bertBytes.asSlice()).unwrap()).unwrap()
    let bIds = bertTok.encodeIds("CAFÉ playing").unwrap()
    assertEq(bIds.len(), 3)
    assertEq(bIds[0], 3) // cafe
    assertEq(bIds[1], 1) // play
    assertEq(bIds[2], 2) // ##ing
    assertEq(bertTok.decode(bIds.asSlice(), true).unwrap().asStr(), "cafe playing")
}
