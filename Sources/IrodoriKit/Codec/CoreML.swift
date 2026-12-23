import CoreML
import Foundation

func floatArray(_ shape: [Int], values: [Float]) throws -> MLMultiArray {
    guard !values.isEmpty, shape.reduce(1, *) == values.count else {
        throw IrodoriTTSError.generation("Wrong Core ML tensor length")
    }
    let array = try MLMultiArray(shape: shape.map(NSNumber.init(value:)), dataType: .float32)
    values.withUnsafeBufferPointer {
        array.dataPointer.assumingMemoryBound(to: Float.self).update(from: $0.baseAddress!, count: $0.count)
    }
    return array
}

func features(_ arrays: [String: MLMultiArray]) throws -> MLDictionaryFeatureProvider {
    try MLDictionaryFeatureProvider(dictionary: arrays)
}

func tensor(_ result: MLFeatureProvider, _ key: String) throws -> MLMultiArray {
    guard let array = result.featureValue(for: key)?.multiArrayValue else {
        throw IrodoriTTSError.generation("Core ML output missing: \(key)")
    }
    return array
}
