/// Error types for `tokenizer`.
package tokenizer

import { Debug, Display, Formatter, Result as FmtResult } from "fmt"
import { Result as StdResult } from "result"
import "io"
import "json"
import "regex"
import "gguf"

@derive(Clone, Copy, PartialEq, Eq, Debug)
public enum ErrorKind {
    Io
    Json
    Gguf
    Regex
    InvalidFormat
    InvalidBase64
    InvalidUtf8
    UnsupportedModel
    UnsupportedNormalizer
    UnsupportedPreTokenizer
    UnsupportedPostProcessor
    UnsupportedDecoder
    UnknownTokenId
    LimitExceeded
}

@derive(Clone, Debug)
public struct Error {
    kind: ErrorKind
    message: string
}

public type Result<T> = StdResult<T, Error>

implement Error {
    public func new(kind: ErrorKind, message: string) -> Error {
        Error { kind, message }
    }

    public func fromIo(err: io.Error) -> Error {
        Error { kind: ErrorKind.Io, message: format("{err}") }
    }

    public func fromJson(err: json.Error) -> Error {
        Error { kind: ErrorKind.Json, message: format("{err}") }
    }

    public func fromGguf(err: gguf.Error) -> Error {
        Error { kind: ErrorKind.Gguf, message: format("{err}") }
    }

    public func fromRegex(err: regex.Error) -> Error {
        Error { kind: ErrorKind.Regex, message: format("{err}") }
    }

    public func kind(&self) -> ErrorKind { self.kind }
    public func message(&self) -> &string { self.message.asStr() }
}

implement Display for Error {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        write(f, "{:?}: {}", self.kind, self.message.asStr())
    }
}
