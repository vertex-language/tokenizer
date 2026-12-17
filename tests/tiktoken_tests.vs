// Tiktoken (.tiktoken) base64 rank-file loading, presets, and error validation tests.
package tokenizer_tests

import "tokenizer"
import { Tokenizer, TiktokenPreset, TiktokenConfig, ErrorKind } from "tokenizer"

func b64Encode(bytes: &[uint8]) -> string {
    let alpha: &[uint8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    var out = String.withCapacity(((bytes.len() + 2) / 3) * 4)
    var i: uint = 0
    while i < bytes.len() {
        let b0 = bytes[i] as uint32
        let has1 = i + 1 < bytes.len()
        let has2 = i + 2 < bytes.len()
        let b1: uint32 = if has1 { bytes[i + 1] as uint32 } else { 0 }
        let b2: uint32 = if has2 { bytes[i + 2] as uint32 } else { 0 }
        let triple = (b0 << 16) | (b1 << 8) | b2
        out.push(alpha[((triple >> 18) & 0x3F) as uint] as char)
        out.push(alpha[((triple >> 12) & 0x3F) as uint] as char)
        out.push(if has1 { alpha[((triple >> 6) & 0x3F) as uint] as char } else { '=' })
        out.push(if has2 { alpha[(triple & 0x3F) as uint] as char } else { '=' })
        i += 3
    }
    out
}

func buildMiniTiktoken() -> string {
    var lines = String.new()
    // All 256 single bytes at ranks 0..255
    var b: uint = 0
    while b < 256 {
        let one = [b as uint8]
        lines.pushStr(format("{} {b}\n", b64Encode(&one[..])).asStr())
        b += 1
    }
    // Merged multi-byte pieces (ranks 256..265)
    let words = ["He", "ll", "Hell", "Hello", " w", " wo", " wor", " worl", " world"]
    var wi: uint = 0
    while wi < words.len() {
        let rank = 256 + wi
        lines.pushStr(format("{} {rank}\n", b64Encode(words[wi].asBytes())).asStr())
        wi += 1
    }
    lines
}

@test
func tiktokenPresetsRoundTripAndSpecials() {
    let data = buildMiniTiktoken()
    let tok = Tokenizer.fromTiktoken(data.asStr(), TiktokenPreset.O200kBase).unwrap()

    let sample = "Hello, world! 12345 🚀 日本語"
    let enc = tok.encode(sample).unwrap()
    assertEq(enc.ids()[0], 259) // "Hello"
    assertEq(enc.ids()[2], 264) // " world"
    assertEq(tok.decode(enc.ids(), true).unwrap().asStr(), sample)

    // Preset special token <|endoftext|> = 199999
    let spIds = tok.encodeIds("Hello<|endoftext|>").unwrap()
    assertEq(spIds.len(), 2)
    assertEq(spIds[0], 259)
    assertEq(spIds[1], 199999)
    assertEq(tok.decode(spIds.asSlice(), true).unwrap().asStr(), "Hello")
    assertEq(tok.decode(spIds.asSlice(), false).unwrap().asStr(), "Hello<|endoftext|>")

    // Llama3 preset special token <|eot_id|> = 128009
    let llama = Tokenizer.fromTiktoken(data.asStr(), TiktokenPreset.Llama3).unwrap()
    assertEq(llama.eosId().unwrap(), 128001)
    assertEq(llama.eotId().unwrap(), 128009)
    let lIds = llama.encodeIds("Hello<|eot_id|>").unwrap()
    assertEq(lIds[1], 128009)
}

@test
func tiktokenInvalidInputsRejected() {
    let cfg = TiktokenConfig.new(r"\S+")
    assertEq(
        Tokenizer.fromTiktokenWith("not_valid_base64!!! 0\n", &cfg).unwrapErr().kind(),
        ErrorKind.InvalidBase64,
    )
    assertEq(
        Tokenizer.fromTiktokenWith("QQ== notanumber\n", &cfg).unwrapErr().kind(),
        ErrorKind.InvalidFormat,
    )
    assertEq(
        Tokenizer.fromTiktokenWith("missing_space_line\n", &cfg).unwrapErr().kind(),
        ErrorKind.InvalidFormat,
    )
}
