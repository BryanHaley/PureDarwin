// AppleABI.swift - members that macOS's Foundation declares with Objective-C format and option types, by the names
// apps built against macOS call. The types are NSUInteger enums and options, passed as UInt
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
@_exported import Foundation

private func _plistFormat(_ raw: UInt) -> PropertyListDecoder.PropertyListFormat {
	switch raw {
	case 1: return .openStep
	case 200: return .binary
	default: return .xml
	}
}

private func _plistRaw(_ format: PropertyListDecoder.PropertyListFormat) -> UInt {
	switch format {
	case .openStep: return 1
	case .binary: return 200
	default: return 100
	}
}

extension PropertyListEncoder {
	@_silgen_name("$s10Foundation19PropertyListEncoderC12outputFormatSo010NSPropertycF0VvsTj")
	@usableFromInline internal func _pdSetOutputFormat(_ newValue: UInt) {
		outputFormat = _plistFormat(newValue)
	}
}

extension PropertyListDecoder {
	@_silgen_name("$s10Foundation19PropertyListDecoderC6decode_4from6formatxxm_AA4DataVSo010NSPropertyC6FormatVztKSeRz")
	@usableFromInline internal func _pdDecode<T: Decodable>(_ type: T.Type, from data: Data, format: inout UInt) throws -> T {
		var f = _plistFormat(format)
		let value = try decode(type, from: data, format: &f)
		format = _plistRaw(f)
		return value
	}
}

extension Data {
	@_silgen_name("$s10Foundation4DataV013base64EncodedB07optionsACSo27NSDataBase64EncodingOptionsV_tF")
	@usableFromInline internal func _pdBase64EncodedData(options: UInt) -> Data {
		base64EncodedData(options: Data.Base64EncodingOptions(rawValue: options))
	}

	@_silgen_name("$s10Foundation4DataV13base64Encoded7optionsACSgACh_So27NSDataBase64DecodingOptionsVtcfC")
	@usableFromInline internal static func _pdInitBase64(_ data: Data, options: UInt) -> Data? {
		Data(base64Encoded: data, options: Data.Base64DecodingOptions(rawValue: options))
	}

	@_silgen_name("$s10Foundation4DataV5range2of7options2inSnySiGSgAC_So19NSDataSearchOptionsVAItF")
	@usableFromInline internal func _pdRange(of data: Data, options: UInt, in range: Range<Int>?) -> Range<Int>? {
		let span = range ?? startIndex..<endIndex
		if data.isEmpty || data.count > span.count { return nil }
		let backwards = options & 1 != 0, anchored = options & 2 != 0
		var starts = Array(span.lowerBound...(span.upperBound - data.count))
		if backwards { starts.reverse() }
		if anchored { starts = Array(starts.prefix(1)) }
		for s in starts where self[s..<s + data.count].elementsEqual(data) { return s..<s + data.count }
		return nil
	}
}
