/// Encoding output, encode options, truncation, padding, and special token IDs.
package tokenizer

/// Default maximum vocabulary size accepted when loading untrusted tokenizer files.
public const DEFAULT_MAX_VOCAB_SIZE: uint = 4_000_000

/// Default piece-cache capacity for BPE encoding.
public const DEFAULT_BPE_CACHE_CAPACITY: uint = 10_000

@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum TruncationDirection {
    Right
    Left
}

@derive(Clone, Copy, PartialEq, Eq, Debug)
public struct TruncationParams {
    public maxLength: uint
    public direction: TruncationDirection
}

implement TruncationParams {
    public func new(maxLength: uint) -> TruncationParams {
        TruncationParams {
            maxLength,
            direction: TruncationDirection.Right,
        }
    }

    public func withDirection(var self, direction: TruncationDirection) -> TruncationParams {
        self.direction = direction
        self
    }
}

@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum PaddingDirection {
    Right
    Left
}

@derive(Clone, Debug)
public struct PaddingParams {
    public padId: uint32
    public padToken: string
    public padTypeId: uint32
    public length: Option<uint> // None = pad to longest in batch
    public direction: PaddingDirection
}

implement PaddingParams {
    public func new(padId: uint32, padToken: &string) -> PaddingParams {
        PaddingParams {
            padId,
            padToken: String.from(padToken),
            padTypeId: 0,
            length: None,
            direction: PaddingDirection.Right,
        }
    }

    public func withLength(var self, length: uint) -> PaddingParams {
        self.length = Some(length)
        self
    }

    public func withDirection(var self, direction: PaddingDirection) -> PaddingParams {
        self.direction = direction
        self
    }
}

@derive(Clone, Copy, PartialEq, Eq, Debug)
public struct SpecialTokens {
    public bosId: Option<uint32>
    public eosId: Option<uint32>
    public eotId: Option<uint32>
    public eomId: Option<uint32>
    public padId: Option<uint32>
    public unkId: Option<uint32>
    public sepId: Option<uint32>
    public clsId: Option<uint32>
    public maskId: Option<uint32>
}

implement SpecialTokens {
    public func empty() -> SpecialTokens {
        SpecialTokens {
            bosId: None,
            eosId: None,
            eotId: None,
            eomId: None,
            padId: None,
            unkId: None,
            sepId: None,
            clsId: None,
            maskId: None,
        }
    }
}

@derive(Clone, Debug)
public struct EncodeOptions {
    public addSpecialTokens: bool
    public parseSpecialTokens: bool
    public returnTokens: bool
    public returnOffsets: bool
    public truncation: Option<TruncationParams>
    public padding: Option<PaddingParams>
}

implement EncodeOptions {
    public func new() -> EncodeOptions {
        EncodeOptions {
            addSpecialTokens: true,
            parseSpecialTokens: true,
            returnTokens: true,
            returnOffsets: false,
            truncation: None,
            padding: None,
        }
    }

    public func withAddSpecialTokens(var self, add: bool) -> EncodeOptions {
        self.addSpecialTokens = add
        self
    }

    public func withParseSpecialTokens(var self, parse: bool) -> EncodeOptions {
        self.parseSpecialTokens = parse
        self
    }

    public func withReturnTokens(var self, ret: bool) -> EncodeOptions {
        self.returnTokens = ret
        self
    }

    public func withReturnOffsets(var self, ret: bool) -> EncodeOptions {
        self.returnOffsets = ret
        self
    }

    public func withTruncation(var self, params: TruncationParams) -> EncodeOptions {
        self.truncation = Some(params)
        self
    }

    public func withPadding(var self, params: PaddingParams) -> EncodeOptions {
        self.padding = Some(params)
        self
    }
}

@derive(Clone, Debug)
public struct Encoding {
    ids: Vec<uint32>
    tokens: Vec<string>
    offsets: Vec<(uint, uint)>
    typeIds: Vec<uint32>
    specialTokensMask: Vec<uint8>
    attentionMask: Vec<uint8>
}

implement Encoding {
    internal func empty() -> Encoding {
        Encoding {
            ids: Vec.new(),
            tokens: Vec.new(),
            offsets: Vec.new(),
            typeIds: Vec.new(),
            specialTokensMask: Vec.new(),
            attentionMask: Vec.new(),
        }
    }

    internal func fromParts(
        ids: Vec<uint32>,
        tokens: Vec<string>,
        offsets: Vec<(uint, uint)>,
        typeIds: Vec<uint32>,
        specialTokensMask: Vec<uint8>,
        attentionMask: Vec<uint8>,
    ) -> Encoding {
        Encoding {
            ids,
            tokens,
            offsets,
            typeIds,
            specialTokensMask,
            attentionMask,
        }
    }

    public func len(&self) -> uint { self.ids.len() }
    public func isEmpty(&self) -> bool { self.ids.isEmpty() }

    public func ids(&self) -> &[uint32] { self.ids.asSlice() }
    public func tokens(&self) -> &[string] { self.tokens.asSlice() }
    public func offsets(&self) -> &[(uint, uint)] { self.offsets.asSlice() }
    public func typeIds(&self) -> &[uint32] { self.typeIds.asSlice() }
    public func specialTokensMask(&self) -> &[uint8] { self.specialTokensMask.asSlice() }
    public func attentionMask(&self) -> &[uint8] { self.attentionMask.asSlice() }

    public func intoIds(self) -> Vec<uint32> { self.ids }

    internal func truncate(&mut self, params: &TruncationParams) {
        if self.ids.len() <= params.maxLength {
            return
        }
        let maxLen = params.maxLength
        match params.direction {
            TruncationDirection.Right => {
                self.ids.truncate(maxLen)
                if self.tokens.len() > maxLen { self.tokens.truncate(maxLen) }
                if self.offsets.len() > maxLen { self.offsets.truncate(maxLen) }
                self.typeIds.truncate(maxLen)
                self.specialTokensMask.truncate(maxLen)
                self.attentionMask.truncate(maxLen)
            }
            TruncationDirection.Left => {
                let drop = self.ids.len() - maxLen
                self.ids = sliceDropPrefixU32(self.ids.asSlice(), drop)
                if !self.tokens.isEmpty() {
                    self.tokens = sliceDropPrefixStr(self.tokens.asSlice(), drop)
                }
                if !self.offsets.isEmpty() {
                    self.offsets = sliceDropPrefixOffset(self.offsets.asSlice(), drop)
                }
                self.typeIds = sliceDropPrefixU32(self.typeIds.asSlice(), drop)
                self.specialTokensMask = sliceDropPrefixU8(self.specialTokensMask.asSlice(), drop)
                self.attentionMask = sliceDropPrefixU8(self.attentionMask.asSlice(), drop)
            }
        }
    }

    internal func padTo(&mut self, targetLen: uint, params: &PaddingParams, keepTokens: bool, keepOffsets: bool) {
        if self.ids.len() >= targetLen {
            return
        }
        let padCount = targetLen - self.ids.len()
        match params.direction {
            PaddingDirection.Right => {
                var i: uint = 0
                while i < padCount {
                    self.ids.push(params.padId)
                    if keepTokens { self.tokens.push(params.padToken.clone()) }
                    if keepOffsets { self.offsets.push((0, 0)) }
                    self.typeIds.push(params.padTypeId)
                    self.specialTokensMask.push(1)
                    self.attentionMask.push(0)
                    i += 1
                }
            }
            PaddingDirection.Left => {
                var newIds: Vec<uint32> = Vec.withCapacity(targetLen)
                var newTokens: Vec<string> = if keepTokens { Vec.withCapacity(targetLen) } else { Vec.new() }
                var newOffsets: Vec<(uint, uint)> = if keepOffsets { Vec.withCapacity(targetLen) } else { Vec.new() }
                var newTypeIds: Vec<uint32> = Vec.withCapacity(targetLen)
                var newSpecial: Vec<uint8> = Vec.withCapacity(targetLen)
                var newAttn: Vec<uint8> = Vec.withCapacity(targetLen)

                var i: uint = 0
                while i < padCount {
                    newIds.push(params.padId)
                    if keepTokens { newTokens.push(params.padToken.clone()) }
                    if keepOffsets { newOffsets.push((0, 0)) }
                    newTypeIds.push(params.padTypeId)
                    newSpecial.push(1)
                    newAttn.push(0)
                    i += 1
                }
                var j: uint = 0
                while j < self.ids.len() {
                    newIds.push(self.ids[j])
                    if keepTokens && j < self.tokens.len() { newTokens.push(self.tokens[j].clone()) }
                    if keepOffsets && j < self.offsets.len() { newOffsets.push(self.offsets[j]) }
                    newTypeIds.push(self.typeIds[j])
                    newSpecial.push(self.specialTokensMask[j])
                    newAttn.push(self.attentionMask[j])
                    j += 1
                }
                self.ids = newIds
                self.tokens = newTokens
                self.offsets = newOffsets
                self.typeIds = newTypeIds
                self.specialTokensMask = newSpecial
                self.attentionMask = newAttn
            }
        }
    }
}

func sliceDropPrefixU32(s: &[uint32], drop: uint) -> Vec<uint32> {
    var out: Vec<uint32> = Vec.withCapacity(s.len() - drop)
    var i = drop
    while i < s.len() { out.push(s[i]); i += 1 }
    out
}

func sliceDropPrefixU8(s: &[uint8], drop: uint) -> Vec<uint8> {
    var out: Vec<uint8> = Vec.withCapacity(s.len() - drop)
    var i = drop
    while i < s.len() { out.push(s[i]); i += 1 }
    out
}

func sliceDropPrefixStr(s: &[string], drop: uint) -> Vec<string> {
    var out: Vec<string> = Vec.withCapacity(s.len() - drop)
    var i = drop
    while i < s.len() { out.push(s[i].clone()); i += 1 }
    out
}

func sliceDropPrefixOffset(s: &[(uint, uint)], drop: uint) -> Vec<(uint, uint)> {
    var out: Vec<(uint, uint)> = Vec.withCapacity(s.len() - drop)
    var i = drop
    while i < s.len() { out.push(s[i]); i += 1 }
    out
}
