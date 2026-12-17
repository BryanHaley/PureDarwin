// StringContents.swift - strings read from a file or URL without naming the encoding
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: APSL-2.0
@_exported import FoundationEssentials

extension String {
	public init(contentsOfFile path: __shared String) throws {
		try self.init(contentsOfFile: path, encoding: .utf8)
	}

	public init(contentsOf url: __shared URL) throws {
		try self.init(contentsOf: url, encoding: .utf8)
	}
}

extension StringProtocol {
	public func replacingCharacters<T: StringProtocol, R: RangeExpression>(in range: R, with replacement: T) -> String where R.Bound == Index {
		var s = String(self)
		let r = range.relative(to: self)
		let lo = s.index(s.startIndex, offsetBy: distance(from: startIndex, to: r.lowerBound))
		let hi = s.index(s.startIndex, offsetBy: distance(from: startIndex, to: r.upperBound))
		s.replaceSubrange(lo..<hi, with: replacement)
		return s
	}
}

extension StringProtocol {
	public func localizedStandardContains<T: StringProtocol>(_ other: T) -> Bool { localizedCaseInsensitiveContains(other) }
}

// members macOS's Foundation has that apps built against it call
extension StringProtocol {
	public func appending<T: StringProtocol>(_ aString: T) -> String { String(self) + String(aString) }
	public var hash: Int { (String(self) as NSString).hash }
	public var decomposedStringWithCanonicalMapping: String { (String(self) as NSString).decomposedStringWithCanonicalMapping }
	public var precomposedStringWithCanonicalMapping: String { (String(self) as NSString).precomposedStringWithCanonicalMapping }

	public func enumerateLines(invoking body: @escaping (_ line: String, _ stop: inout Bool) -> Void) {
		var stop = false
		for line in String(self).split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }) {
			body(String(line), &stop)
			if stop { break }
		}
	}
}

extension String {
	public static func localizedName(of encoding: String.Encoding) -> String {
		switch encoding {
		case .ascii: return "Western (ASCII)"
		case .utf8: return "Unicode (UTF-8)"
		case .utf16: return "Unicode (UTF-16)"
		case .utf16BigEndian: return "Unicode (UTF-16BE)"
		case .utf16LittleEndian: return "Unicode (UTF-16LE)"
		case .utf32: return "Unicode (UTF-32)"
		case .utf32BigEndian: return "Unicode (UTF-32BE)"
		case .utf32LittleEndian: return "Unicode (UTF-32LE)"
		case .isoLatin1: return "Western (ISO Latin 1)"
		case .macOSRoman: return "Western (Mac OS Roman)"
		case .windowsCP1252: return "Western (Windows Latin 1)"
		default: return ""
		}
	}
}
