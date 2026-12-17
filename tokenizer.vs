/// Unified `Tokenizer` facade combining all models, pipeline stages, and format loaders.
package tokenizer

import { HashMap } from "collections"
import { Debug, Formatter, Result as FmtResult } from "fmt"
import "fs"
import "gguf"
import { Path } from "path"

internal enum TokenModel {
    Bpe(BpeModel)
    Unigram(UnigramModel)
    WordPiece(WordPieceModel)
    WordLevel(WordLevelModel)
}

implement TokenModel {
    internal func encodePiece(&self, piece: &string) -> Vec<uint32> {
        match self {
            TokenModel.Bpe(m) => m.encodePiece(piece)
            TokenModel.Unigram(m) => m.encodePiece(piece)
            TokenModel.WordPiece(m) => m.encodePiece(piece)
            TokenModel.WordLevel(m) => m.encodePiece(piece)
        }
    }
}

/// A compiled tokenizer supporting BPE, Unigram, WordPiece, and WordLevel models
/// loaded from Hugging Face `tokenizer.json`, GGUF `tokenizer.ggml.*`, or Tiktoken.
public struct Tokenizer {
    model: TokenModel
    vocab: HashMap<string, uint32>
    idToToken: Vec<Option<string>>
    /// Optional raw byte mapping per token ID (populated for raw-byte Tiktoken models).
    rawIdToBytes: Vec<Option<Vec<uint8>>>
    vocabCount: uint
    preSpecial: SpecialMatcher
    postNormSpecial: SpecialMatcher
    specialIdSet: HashMap<uint32, bool>
    normalizer: Normalizer
    preTokenizer: PreTokenizer
    postProcessor: PostProcessor
    decoder: Decoder
    specialTokens: SpecialTokens
    chatTemplate: Option<string>
}

implement Tokenizer {
    internal func newInternal(
        model: TokenModel,
        vocab: HashMap<string, uint32>,
        idToToken: Vec<Option<string>>,
        rawIdToBytes: Vec<Option<Vec<uint8>>>,
        addedTokens: Vec<AddedToken>,
        normalizer: Normalizer,
        preTokenizer: PreTokenizer,
        postProcessor: PostProcessor,
        decoder: Decoder,
        specialTokens: SpecialTokens,
        chatTemplate: Option<string>,
    ) -> Tokenizer {
        var vocabCount: uint = 0
        var i: uint = 0
        while i < idToToken.len() {
            if idToToken[i].isSome() {
                vocabCount += 1
            }
            i += 1
        }
        var specialIdSet: HashMap<uint32, bool> = HashMap.new()
        var ai: uint = 0
        while ai < addedTokens.len() {
            if addedTokens[ai].special {
                specialIdSet.insert(addedTokens[ai].id, true)
            }
            ai += 1
        }
        if let Some(id) = specialTokens.bosId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.eosId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.eotId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.eomId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.padId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.sepId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.clsId { specialIdSet.insert(id, true) }
        if let Some(id) = specialTokens.maskId { specialIdSet.insert(id, true) }

        let preSpecial = SpecialMatcher.build(addedTokens.clone(), false)
        let postNormSpecial = SpecialMatcher.build(addedTokens, true)

        Tokenizer {
            model,
            vocab,
            idToToken,
            rawIdToBytes,
            vocabCount,
            preSpecial,
            postNormSpecial,
            specialIdSet,
            normalizer,
            preTokenizer,
            postProcessor,
            decoder,
            specialTokens,
            chatTemplate,
        }
    }

    // --- Constructors ---

    /// Loads a tokenizer from a Hugging Face `tokenizer.json` string.
    public func fromJson(jsonStr: &string) -> Result<Tokenizer> {
        loadFromHfJson(jsonStr, None)
    }

    /// Loads a tokenizer from Hugging Face `tokenizer.json` plus an optional
    /// `tokenizer_config.json` string.
    public func fromJsonWithConfig(jsonStr: &string, configJson: Option<&string>) -> Result<Tokenizer> {
        loadFromHfJson(jsonStr, configJson)
    }

    /// Loads a Hugging Face `tokenizer.json` file from disk.
    public func fromFileBlocking(path: &string) -> Result<Tokenizer> {
        let jsonStr = match fs.readTextBlocking(path) {
            Ok(s) => s
            Err(e) => return Err(Error.fromIo(e))
        }
        loadFromHfJson(jsonStr.asStr(), None)
    }

    /// Loads a Hugging Face `tokenizer.json` file plus an optional `tokenizer_config.json` path.
    public func fromFilesBlocking(jsonPath: &string, configPath: Option<&string>) -> Result<Tokenizer> {
        let jsonStr = match fs.readTextBlocking(jsonPath) {
            Ok(s) => s
            Err(e) => return Err(Error.fromIo(e))
        }
        match configPath {
            Some(cp) => {
                let cfg = match fs.readTextBlocking(cp) {
                    Ok(s) => s
                    Err(e) => return Err(Error.fromIo(e))
                }
                loadFromHfJson(jsonStr.asStr(), Some(cfg.asStr()))
            }
            None => loadFromHfJson(jsonStr.asStr(), None)
        }
    }

    /// Loads `tokenizer.json` (and sibling `tokenizer_config.json` if present)
    /// from a model directory.
    public func fromDirBlocking(dirPath: &string) -> Result<Tokenizer> {
        let dir = Path.from(dirPath)
        let tokPath = dir.join("tokenizer.json")
        let cfgPath = dir.join("tokenizer_config.json")
        let jsonStr = match fs.readTextBlocking(tokPath.asStr()) {
            Ok(s) => s
            Err(e) => return Err(Error.fromIo(e))
        }
        match fs.readTextBlocking(cfgPath.asStr()) {
            Ok(cfg) => loadFromHfJson(jsonStr.asStr(), Some(cfg.asStr()))
            Err(_) => loadFromHfJson(jsonStr.asStr(), None)
        }
    }

    /// Loads a tokenizer from a `.tiktoken` rank file string and a built-in preset.
    public func fromTiktoken(contents: &string, preset: TiktokenPreset) -> Result<Tokenizer> {
        let cfg = preset.config()?
        loadFromTiktoken(contents, &cfg)
    }

    /// Loads a tokenizer from a `.tiktoken` rank file string and custom config.
    public func fromTiktokenWith(contents: &string, config: &TiktokenConfig) -> Result<Tokenizer> {
        loadFromTiktoken(contents, config)
    }

    /// Loads a `.tiktoken` file from disk using a built-in preset.
    public func fromTiktokenFileBlocking(path: &string, preset: TiktokenPreset) -> Result<Tokenizer> {
        let contents = match fs.readTextBlocking(path) {
            Ok(s) => s
            Err(e) => return Err(Error.fromIo(e))
        }
        Tokenizer.fromTiktoken(contents.asStr(), preset)
    }

    /// Loads an embedded tokenizer directly from a parsed `gguf.Header`.
    public func fromGgufHeader(header: &gguf.Header) -> Result<Tokenizer> {
        let opts = GgufLoadOptions.new()
        loadFromGgufHeader(header, &opts)
    }

    /// Loads an embedded tokenizer from a parsed `gguf.Header` with custom options.
    public func fromGgufHeaderWith(header: &gguf.Header, opts: &GgufLoadOptions) -> Result<Tokenizer> {
        loadFromGgufHeader(header, opts)
    }

    /// Loads an embedded tokenizer from a `.gguf` file on disk (header-only;
    /// never maps or reads weight tensors).
    public func fromGgufFileBlocking(path: &string) -> Result<Tokenizer> {
        let header = match gguf.readFileHeaderBlocking(path) {
            Ok(h) => h
            Err(e) => return Err(Error.fromGguf(e))
        }
        Tokenizer.fromGgufHeader(&header)
    }

    // --- Inspection ---

    public func vocabSize(&self) -> uint { self.vocabCount }

    public func tokenToId(&self, token: &string) -> Option<uint32> {
        self.vocab.get(token).copied()
    }

    public func idToToken(&self, id: uint32) -> Option<&string> {
        let idx = id as uint
        if idx >= self.idToToken.len() {
            return None
        }
        match &self.idToToken[idx] {
            Some(s) => Some(s.asStr())
            None => None
        }
    }

    internal func containsId(&self, id: uint32) -> bool {
        let idx = id as uint
        if idx < self.idToToken.len() && self.idToToken[idx].isSome() {
            return true
        }
        idx < self.rawIdToBytes.len() && self.rawIdToBytes[idx].isSome()
    }

    public func isSpecialToken(&self, id: uint32) -> bool {
        self.specialIdSet.containsKey(&id)
    }

    public func specialTokens(&self) -> &SpecialTokens { &self.specialTokens }
    public func bosId(&self) -> Option<uint32> { self.specialTokens.bosId }
    public func eosId(&self) -> Option<uint32> { self.specialTokens.eosId }
    public func eotId(&self) -> Option<uint32> { self.specialTokens.eotId }
    public func padId(&self) -> Option<uint32> { self.specialTokens.padId }
    public func unkId(&self) -> Option<uint32> { self.specialTokens.unkId }

    public func chatTemplate(&self) -> Option<&string> {
        match &self.chatTemplate {
            Some(s) => Some(s.asStr())
            None => None
        }
    }

    // --- Encoding ---

    /// Encodes `text` using default options (`addSpecialTokens = true`, `parseSpecialTokens = true`).
    public func encode(&self, text: &string) -> Result<Encoding> {
        let opts = EncodeOptions.new()
        self.encodeWith(text, &opts)
    }

    /// Encodes `text` with explicit options.
    public func encodeWith(&self, text: &string, opts: &EncodeOptions) -> Result<Encoding> {
        let raw = self.encodeRaw(text, opts.parseSpecialTokens, opts.returnTokens, opts.returnOffsets)
        var enc = self.postProcessor.process(raw, None, opts.addSpecialTokens, opts.returnTokens, opts.returnOffsets)
        if let Some(trunc) = &opts.truncation {
            enc.truncate(trunc)
        }
        if let Some(pad) = &opts.padding {
            if let Some(targetLen) = pad.length {
                enc.padTo(targetLen, pad, opts.returnTokens, opts.returnOffsets)
            }
        }
        Ok(enc)
    }

    /// Encodes a pair `(a, b)` (e.g., for BERT/RoBERTa classification or cross-encoders).
    public func encodePair(&self, a: &string, b: &string, opts: &EncodeOptions) -> Result<Encoding> {
        let rawA = self.encodeRaw(a, opts.parseSpecialTokens, opts.returnTokens, opts.returnOffsets)
        let rawB = self.encodeRaw(b, opts.parseSpecialTokens, opts.returnTokens, opts.returnOffsets)
        var enc = self.postProcessor.process(rawA, Some(rawB), opts.addSpecialTokens, opts.returnTokens, opts.returnOffsets)
        if let Some(trunc) = &opts.truncation {
            enc.truncate(trunc)
        }
        if let Some(pad) = &opts.padding {
            if let Some(targetLen) = pad.length {
                enc.padTo(targetLen, pad, opts.returnTokens, opts.returnOffsets)
            }
        }
        Ok(enc)
    }

    /// Fast path returning only token IDs (skips token string & offset allocations).
    public func encodeIds(&self, text: &string) -> Result<Vec<uint32>> {
        let opts = EncodeOptions.new().withReturnTokens(false).withReturnOffsets(false)
        let enc = self.encodeWith(text, &opts)?
        Ok(enc.intoIds())
    }

    /// Encodes a batch of strings, applying batch-longest padding when `opts.padding` has `length == None`.
    public func encodeBatch(&self, texts: &[&string], opts: &EncodeOptions) -> Result<Vec<Encoding>> {
        var encs: Vec<Encoding> = Vec.withCapacity(texts.len())
        var maxLen: uint = 0
        var i: uint = 0
        while i < texts.len() {
            var itemOpts = opts.clone()
            itemOpts.padding = None
            let enc = self.encodeWith(texts[i], &itemOpts)?
            if enc.len() > maxLen {
                maxLen = enc.len()
            }
            encs.push(enc)
            i += 1
        }
        if let Some(pad) = &opts.padding {
            let target = match pad.length {
                Some(l) => l
                None => maxLen
            }
            var j: uint = 0
            while j < encs.len() {
                encs[j].padTo(target, pad, opts.returnTokens, opts.returnOffsets)
                j += 1
            }
        }
        Ok(encs)
    }

    func encodeRaw(
        &self,
        text: &string,
        parseSpecialTokens: bool,
        keepTokens: bool,
        keepOffsets: bool,
    ) -> RawEncoded {
        var out = RawEncoded.new()
        if text.isEmpty() {
            return out
        }

        // Stage 1: pre-normalizer added/special token split
        let preSegs = if parseSpecialTokens && !self.preSpecial.isEmpty() {
            self.preSpecial.split(text, 0)
        } else {
            vec[TextSegment.Text { text: String.from(text), start: 0, end: text.len() }]
        }

        var si: uint = 0
        while si < preSegs.len() {
            match &preSegs[si] {
                TextSegment.Added { id, content, special, start, end } => {
                    out.ids.push(*id)
                    if keepTokens { out.tokens.push(content.clone()) }
                    if keepOffsets { out.offsets.push((*start, *end)) }
                    out.specialMask.push(if *special { 1 } else { 0 })
                }
                TextSegment.Text { text: segText, start: segStart, end: _ } => {
                    // Stage 2: Normalizer
                    let normText = self.normalizer.normalize(segText.asStr())
                    if normText.isEmpty() {
                        si += 1
                        continue
                    }

                    // Stage 2b: post-normalizer added tokens (normalized = true)
                    let normSegs = if parseSpecialTokens && !self.postNormSpecial.isEmpty() {
                        self.postNormSpecial.split(normText.asStr(), *segStart)
                    } else {
                        vec[TextSegment.Text { text: normText, start: *segStart, end: *segStart + segText.len() }]
                    }

                    var ni: uint = 0
                    while ni < normSegs.len() {
                        match &normSegs[ni] {
                            TextSegment.Added { id, content, special, start, end } => {
                                out.ids.push(*id)
                                if keepTokens { out.tokens.push(content.clone()) }
                                if keepOffsets { out.offsets.push((*start, *end)) }
                                out.specialMask.push(if *special { 1 } else { 0 })
                            }
                            TextSegment.Text { text: nt, start: nStart, end: _ } => {
                                // Stage 3: PreTokenizer
                                let preTokens = self.preTokenizer.preTokenize(nt.asStr(), *nStart)
                                var pi: uint = 0
                                while pi < preTokens.len() {
                                    let pt = &preTokens[pi]
                                    // Stage 4: Model
                                    let ids = self.model.encodePiece(pt.text.asStr())
                                    var ki: uint = 0
                                    while ki < ids.len() {
                                        let tid = ids[ki]
                                        out.ids.push(tid)
                                        if keepTokens {
                                            match self.idToToken(tid) {
                                                Some(s) => out.tokens.push(String.from(s))
                                                None => out.tokens.push(String.new())
                                            }
                                        }
                                        if keepOffsets {
                                            out.offsets.push((pt.start, pt.end))
                                        }
                                        out.specialMask.push(if self.isSpecialToken(tid) { 1 } else { 0 })
                                        ki += 1
                                    }
                                    pi += 1
                                }
                            }
                        }
                        ni += 1
                    }
                }
            }
            si += 1
        }
        out
    }

    // --- Decoding ---

    /// Decodes `ids` into UTF-8 text. If `skipSpecialTokens` is `true`, special
    /// tokens are omitted.
    public func decode(&self, ids: &[uint32], skipSpecialTokens: bool) -> Result<string> {
        let isRaw = !self.rawIdToBytes.isEmpty()
        var tokens: Vec<string> = Vec.withCapacity(ids.len())
        var raws: Vec<Vec<uint8>> = if isRaw { Vec.withCapacity(ids.len()) } else { Vec.new() }

        var i: uint = 0
        while i < ids.len() {
            let id = ids[i]
            if !self.containsId(id) {
                return Err(Error.new(
                    ErrorKind.UnknownTokenId,
                    format("token id {id} is out of vocabulary range"),
                ))
            }
            if skipSpecialTokens && self.isSpecialToken(id) {
                i += 1
                continue
            }
            if isRaw {
                let idx = id as uint
                if idx < self.rawIdToBytes.len() {
                    if let Some(b) = &self.rawIdToBytes[idx] {
                        raws.push(b.clone())
                        i += 1
                        continue
                    }
                }
                if let Some(s) = self.idToToken(id) {
                    raws.push(bytesToVec(s.asBytes()))
                }
            } else {
                if let Some(s) = self.idToToken(id) {
                    tokens.push(String.from(s))
                }
            }
            i += 1
        }

        let bytes = if isRaw {
            self.decoder.decodeToBytes(&[], Some(raws.asSlice()), true)
        } else {
            self.decoder.decodeToBytes(tokens.asSlice(), None, true)
        }
        let (text, _) = decodeUtf8StreamBytes(bytes.asSlice(), false)
        Ok(text)
    }

    internal func decodeSingleTokenToBytes(&self, id: uint32, isFirstInStream: bool) -> Result<Vec<uint8>> {
        let isRaw = !self.rawIdToBytes.isEmpty()
        if isRaw {
            let idx = id as uint
            if idx < self.rawIdToBytes.len() {
                if let Some(b) = &self.rawIdToBytes[idx] {
                    return Ok(b.clone())
                }
            }
            if let Some(s) = self.idToToken(id) {
                return Ok(bytesToVec(s.asBytes()))
            }
            return Ok(Vec.new())
        }
        let tokStr = match self.idToToken(id) {
            Some(s) => String.from(s)
            None => String.new()
        }
        let one = vec[tokStr]
        Ok(self.decoder.decodeToBytes(one.asSlice(), None, isFirstInStream))
    }

    /// Creates a stateful streaming UTF-8 detokenizer for token-by-token generation.
    public func decodeStream<a>(&a self, skipSpecialTokens: bool) -> DecodeStream<a> {
        DecodeStream.new(self, skipSpecialTokens)
    }
}

implement Debug for Tokenizer {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        write(f, "Tokenizer(vocabSize={})", self.vocabCount)
    }
}
