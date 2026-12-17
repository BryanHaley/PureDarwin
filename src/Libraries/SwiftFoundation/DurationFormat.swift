// DurationFormat.swift - Duration.UnitsFormatStyle, as macOS's Foundation declares it, formatted in English
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
@_exported import Foundation

extension Duration {
	public struct UnitsFormatStyle: FormatStyle, Sendable {
		public struct Unit: Codable, Hashable, Sendable {
			let rank: Int
			public static var weeks: Self { Self(rank: 0) }
			public static var days: Self { Self(rank: 1) }
			public static var hours: Self { Self(rank: 2) }
			public static var minutes: Self { Self(rank: 3) }
			public static var seconds: Self { Self(rank: 4) }
			public static var milliseconds: Self { Self(rank: 5) }
			public static var microseconds: Self { Self(rank: 6) }
			public static var nanoseconds: Self { Self(rank: 7) }

			var nanos: Double { [604_800e9, 86_400e9, 3_600e9, 60e9, 1e9, 1e6, 1e3, 1][rank] }
			func name(_ width: UnitWidth, _ value: Double) -> String {
				let one = value == 1
				switch width.style {
				case 0:
					let n = ["week", "day", "hour", "minute", "second", "millisecond", "microsecond", "nanosecond"][rank]
					return " " + n + (one ? "" : "s")
				case 1, 2:
					if rank == 1 { return one ? " day" : " days" }
					return " " + ["wk", "", "hr", "min", "sec", "ms", "μs", "ns"][rank]
				default:
					return ["w", "d", "h", "m", "s", "ms", "μs", "ns"][rank]
				}
			}
		}

		public struct UnitWidth: Codable, Hashable, Sendable {
			let style: Int
			public static var wide: Self { Self(style: 0) }
			public static var abbreviated: Self { Self(style: 1) }
			public static var condensedAbbreviated: Self { Self(style: 2) }
			public static var narrow: Self { Self(style: 3) }
		}

		public struct ZeroValueUnitsDisplayStrategy: Codable, Hashable, Sendable {
			let length: Int
			public static var hide: Self { Self(length: 0) }
			public static func show(length: Int) -> Self { Self(length: max(length, 1)) }
		}

		public struct FractionalPartDisplayStrategy: Codable, Hashable, Sendable {
			public var minimumLength: Int
			public var maximumLength: Int
			public var roundingRule: FloatingPointRoundingRule
			public var roundingIncrement: Double?

			public init<Range: RangeExpression>(lengthLimits: Range, roundingRule: FloatingPointRoundingRule = .toNearestOrEven, roundingIncrement: Double? = nil) where Range.Bound == Int {
				let r = lengthLimits.relative(to: 0..<Int.max)
				minimumLength = r.lowerBound
				maximumLength = max(r.upperBound - 1, r.lowerBound)
				self.roundingRule = roundingRule
				self.roundingIncrement = roundingIncrement
			}

			public static func show(length: Int, rounded rule: FloatingPointRoundingRule = .toNearestOrEven, increment: Double? = nil) -> Self {
				Self(lengthLimits: length...length, roundingRule: rule, roundingIncrement: increment)
			}

			public static var hide: Self { Self(lengthLimits: 0...0) }

			// FloatingPointRoundingRule isn't Codable, it's coded by its place in this list
			static let rules: [FloatingPointRoundingRule] = [.toNearestOrAwayFromZero, .toNearestOrEven, .up, .down, .towardZero, .awayFromZero]
			enum CodingKeys: String, CodingKey { case minimumLength, maximumLength, roundingRule, roundingIncrement }

			public init(from decoder: Decoder) throws {
				let c = try decoder.container(keyedBy: CodingKeys.self)
				minimumLength = try c.decode(Int.self, forKey: .minimumLength)
				maximumLength = try c.decode(Int.self, forKey: .maximumLength)
				let r = try c.decode(Int.self, forKey: .roundingRule)
				roundingRule = Self.rules.indices.contains(r) ? Self.rules[r] : .toNearestOrEven
				roundingIncrement = try c.decodeIfPresent(Double.self, forKey: .roundingIncrement)
			}

			public func encode(to encoder: Encoder) throws {
				var c = encoder.container(keyedBy: CodingKeys.self)
				try c.encode(minimumLength, forKey: .minimumLength)
				try c.encode(maximumLength, forKey: .maximumLength)
				try c.encode(Self.rules.firstIndex(of: roundingRule) ?? 1, forKey: .roundingRule)
				try c.encodeIfPresent(roundingIncrement, forKey: .roundingIncrement)
			}
		}

		public var locale: Locale
		public var allowedUnits: Set<Unit>
		public var unitWidth: UnitWidth
		public var maximumUnitCount: Int?
		public var zeroValueUnitsDisplay: ZeroValueUnitsDisplayStrategy
		public var fractionalPartDisplay: FractionalPartDisplayStrategy
		public var valueLengthLimits: Range<Int>?

		public init(allowedUnits: Set<Unit>, width: UnitWidth, maximumUnitCount: Int? = nil, zeroValueUnits: ZeroValueUnitsDisplayStrategy = .hide, valueLength: Int? = nil, fractionalPart: FractionalPartDisplayStrategy = .hide) {
			locale = .autoupdatingCurrent
			self.allowedUnits = allowedUnits
			unitWidth = width
			self.maximumUnitCount = maximumUnitCount
			zeroValueUnitsDisplay = zeroValueUnits
			fractionalPartDisplay = fractionalPart
			valueLengthLimits = valueLength.map { $0..<($0 + 1) }
		}

		public func format(_ duration: Duration) -> String {
			let (s, a) = duration.components
			var left = Double(s) * 1e9 + Double(a) / 1e9
			let negative = left < 0
			left = abs(left)
			var units = allowedUnits.sorted { $0.rank < $1.rank }
			if units.isEmpty { units = [.seconds] }
			if let m = maximumUnitCount, m > 0 {
				// the largest units that carry a value
				let first = units.firstIndex { left >= $0.nanos } ?? (units.count - 1)
				units = Array(units[first...].prefix(m))
			}
			var parts: [String] = []
			for (i, u) in units.enumerated() {
				let last = i == units.count - 1
				var value = left / u.nanos
				if !last {
					value = value.rounded(.towardZero)
					left -= value * u.nanos
				}
				if value == 0 && zeroValueUnitsDisplay.length == 0 && !(last && parts.isEmpty) { continue }
				parts.append(number(value, fractional: last) + u.name(unitWidth, value))
			}
			let text = parts.joined(separator: unitWidth.style == 3 ? " " : ", ")
			return negative ? "-" + text : text
		}

		func number(_ value: Double, fractional: Bool) -> String {
			let f = fractionalPartDisplay
			let digits = fractional ? f.maximumLength : 0
			var v = value
			if let inc = f.roundingIncrement, inc > 0 { v = (v / inc).rounded(f.roundingRule) * inc }
			let scale = pow(10.0, Double(digits))
			v = (v * scale).rounded(fractional ? f.roundingRule : .towardZero) / scale
			var text = String(format: "%.\(digits)f", v)
			// trailing zeros beyond the minimum length go
			if digits > f.minimumLength, text.contains(".") {
				while text.hasSuffix("0"), text.split(separator: ".").last!.count > f.minimumLength { text.removeLast() }
				if text.hasSuffix(".") { text.removeLast() }
			}
			if let z = zeroValueUnitsDisplay.length > 1 ? zeroValueUnitsDisplay.length : nil {
				let whole = text.split(separator: ".").first!.count
				if whole < z { text = String(repeating: "0", count: z - whole) + text }
			}
			return text
		}
	}
}

extension FormatStyle where Self == Duration.UnitsFormatStyle {
	public static func units(allowed units: Set<Duration.UnitsFormatStyle.Unit> = [.hours, .minutes, .seconds], width: Duration.UnitsFormatStyle.UnitWidth = .abbreviated, maximumUnitCount: Int? = nil, zeroValueUnits: Duration.UnitsFormatStyle.ZeroValueUnitsDisplayStrategy = .hide, valueLength: Int? = nil, fractionalPart: Duration.UnitsFormatStyle.FractionalPartDisplayStrategy = .hide) -> Self {
		Duration.UnitsFormatStyle(allowedUnits: units, width: width, maximumUnitCount: maximumUnitCount, zeroValueUnits: zeroValueUnits, valueLength: valueLength, fractionalPart: fractionalPart)
	}
}

extension Duration {
	public func formatted<S: FormatStyle>(_ v: S) -> S.FormatOutput where S.FormatInput == Self {
		v.format(self)
	}
}
