#import "ANEBlobResolver.h"

#import <cmath>
#import <cstring>

static ANEGraphArgument *findCall(ANEGraphArgument *argument,
                                  NSString *calleeName) {
    if (!argument) return nil;
    if (argument.kind == ANEGraphArgumentKindCall &&
        [argument.calleeName isEqualToString:calleeName]) return argument;
    for (ANEGraphNamedArgument *child in argument.callArguments) {
        ANEGraphArgument *found = findCall(child.value, calleeName);
        if (found) return found;
    }
    for (ANEGraphArgument *child in argument.elements) {
        ANEGraphArgument *found = findCall(child, calleeName);
        if (found) return found;
    }
    return nil;
}

static BOOL scalarDouble(ANEGraphArgument *argument, double *value) {
    if (!argument) return NO;
    if (argument.kind == ANEGraphArgumentKindCall &&
        argument.callArguments.count == 1 &&
        argument.calleeName && argument.calleeName.length)
        return scalarDouble(argument.callArguments[0].value, value);
    if (argument.kind != ANEGraphArgumentKindInteger &&
        argument.kind != ANEGraphArgumentKindFloatingPoint)
        return NO;
    const char *text = argument.text.UTF8String;
    if (!text) return NO;
    char *end = nullptr;
    double parsed = strtod(text, &end);
    if (end == text || *end || !std::isfinite(parsed)) return NO;
    *value = parsed;
    return YES;
}

static void emitError(ANEDiagnosticEngine *diagnostics, NSString *code,
                      NSString *message, ANESourceRange range) {
    [diagnostics emitSeverity:ANEDiagnosticSeverityError code:code
                      message:message range:range];
}

static BOOL rangeFits(NSUInteger offset, NSUInteger length, NSUInteger limit) {
    return offset <= limit && length <= limit - offset;
}

static NSString *scalarText(ANEGraphArgument *argument) {
    if (!argument) return nil;
    if (argument.text) return argument.text;
    if (argument.kind == ANEGraphArgumentKindCall &&
        argument.callArguments.count == 1)
        return scalarText(argument.callArguments[0].value);
    return nil;
}

static NSData *loadBlob(ANEGraphArgument *blob, NSUInteger expectedBytes,
                        NSURL *modelRoot,
                        ANEDiagnosticEngine *diagnostics) {
    NSString *path = scalarText(blob.namedArguments[@"path"].value);
    NSString *offsetText = scalarText(blob.namedArguments[@"offset"].value);
    if (![path hasPrefix:@"@model_path/"] || !offsetText) {
        emitError(diagnostics, @"ane.model.invalid-blob-reference",
                  @"BLOBFILE requires @model_path and an integer offset",
                  blob.range);
        return nil;
    }
    NSString *rootPath = modelRoot.URLByStandardizingPath.path;
    NSString *relative = [path substringFromIndex:@"@model_path/".length];
    NSString *candidate = [[rootPath stringByAppendingPathComponent:relative]
        stringByStandardizingPath];
    NSString *rootPrefix = [rootPath stringByAppendingString:@"/"];
    if (![candidate hasPrefix:rootPrefix]) {
        emitError(diagnostics, @"ane.model.path-escape",
                  @"BLOBFILE path escapes model root", blob.range);
        return nil;
    }
    NSData *file = [NSData dataWithContentsOfFile:candidate];
    if (!file) {
        emitError(diagnostics, @"ane.model.missing-blob",
            [NSString stringWithFormat:@"cannot read model blob '%@'", candidate],
            blob.range);
        return nil;
    }
    unsigned long long parsedOffset = strtoull(offsetText.UTF8String, NULL, 0);
    if (parsedOffset > NSUIntegerMax ||
        !rangeFits((NSUInteger)parsedOffset, 24, file.length)) {
        emitError(diagnostics, @"ane.model.blob-header-range",
                  @"BLOBFILE chunk header exceeds the file", blob.range);
        return nil;
    }
    const uint8_t *bytes = (const uint8_t *)file.bytes;
    NSUInteger chunkOffset = (NSUInteger)parsedOffset;
    uint32_t magic = 0;
    uint64_t payloadLength = 0;
    uint64_t payloadOffset = 0;
    memcpy(&magic, bytes + chunkOffset, sizeof(magic));
    memcpy(&payloadLength, bytes + chunkOffset + 8, sizeof(payloadLength));
    memcpy(&payloadOffset, bytes + chunkOffset + 16, sizeof(payloadOffset));
    if (magic != 0xDEADBEEFu || payloadLength < expectedBytes ||
        payloadOffset > NSUIntegerMax ||
        !rangeFits((NSUInteger)payloadOffset, expectedBytes, file.length)) {
        emitError(diagnostics, @"ane.model.invalid-blob-header",
                  @"BLOBFILE subheader has invalid magic, size, or payload offset",
                  blob.range);
        return nil;
    }
    // payloadOffset is absolute; 0 is a legitimate absolute file-start read
    // (Apple's loader reads it that way, and the parity fixtures are
    // calibrated to it). Legacy packagers wrote it header-relative (e.g. 24 =
    // right after the subheader); an absolute read of such a nonzero value
    // silently returns a window shifted by the whole chunk header. Reject it
    // loudly instead of miscompiling the constant.
    if (payloadOffset != 0 && payloadOffset < chunkOffset + 24) {
        emitError(diagnostics, @"ane.model.legacy-relative-blob-offset",
                  [NSString stringWithFormat:
                  @"BLOBFILE payload offset %llu lies inside the chunk header at "
                  "offset %llu; legacy header-relative offsets are unsupported - "
                  "rewrite the packager to store the absolute payload offset",
                  (unsigned long long)payloadOffset, (unsigned long long)chunkOffset],
                  blob.range);
        return nil;
    }
    return [file subdataWithRange:NSMakeRange((NSUInteger)payloadOffset,
                                               expectedBytes)];
}

static uint16_t fp16BitsFromFloat(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int biased = static_cast<int>((bits >> 23) & 0xff);
    uint32_t mantissa = bits & 0x7fffffu;
    int exponent;
    if (biased == 0) {
        if (mantissa == 0) return static_cast<uint16_t>(sign);
        exponent = -126;
        while (!(mantissa & 0x800000u)) { mantissa <<= 1; --exponent; }
        mantissa &= 0x7fffffu;
    } else if (biased == 255) {
        return static_cast<uint16_t>(sign | 0x7c00u |
            ((mantissa >> 13) ? 0x200u : 0));
    } else {
        exponent = biased - 127;
    }
    int halfExp = exponent + 15;
    if (halfExp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (halfExp <= 0) {
        if (halfExp < -10) return static_cast<uint16_t>(sign);
        mantissa |= 0x800000u;
        const int shift = 14 - halfExp;
        uint16_t half = static_cast<uint16_t>(sign | (mantissa >> shift));
        if ((mantissa & ((1u << shift) - 1)) >= (1u << (shift - 1))) ++half;
        return half;
    }
    uint16_t half = static_cast<uint16_t>(sign | (halfExp << 10) |
        (mantissa >> 13));
    if ((mantissa & 0x1fffu) > 0x1000u ||
        ((mantissa & 0x1fffu) == 0x1000u && (half & 1))) ++half;
    return half;
}

static float fp16ToFloat(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        float v = std::ldexp(static_cast<float>(mant), -24);
        std::memcpy(&bits, &v, 4);
        bits |= sign;
        std::memcpy(&v, &bits, 4);
        return v;
    }
    if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

static BOOL tensorElementCount(ANEValueType *type, NSUInteger *count) {
    if (type.kind != ANEValueTypeKindTensor || !type.shape.count) return NO;
    NSUInteger elements = 1;
    for (NSNumber *dimension in type.shape) {
        NSUInteger value = dimension.unsignedIntegerValue;
        if (!value || elements > NSUIntegerMax / value) return NO;
        elements *= value;
    }
    *count = elements;
    return YES;
}

static NSUInteger packedBytesForType(ANEElementType type, NSUInteger elements) {
    switch (type) {
        case ANEElementTypeFP16: return elements * 2;
        case ANEElementTypeFP32: return elements * 4;
        case ANEElementTypeInt8:
        case ANEElementTypeUint8:
        case ANEElementTypeFp8E4M3:
        case ANEElementTypeFp8E5M2: return elements;
        case ANEElementTypeUint1: return (elements + 7) / 8;
        case ANEElementTypeUint2: return (elements + 3) / 4;
        case ANEElementTypeUint3: return (elements * 3 + 7) / 8;
        case ANEElementTypeUint4:
        case ANEElementTypeInt4: return (elements + 1) / 2;
        case ANEElementTypeUint6: return (elements * 6 + 7) / 8;
        default: return elements;
    }
}

/// Reads the payload of a `tensor<T, shape>(...)` call argument: either a
/// BLOBFILE chunk or an inline element list. Returns raw bytes in the type's
/// storage form (sub-byte types packed little-endian, low bits first).
static NSData *tensorCallPayload(ANEGraphArgument *call,
                                 ANEValueType *type,
                                 NSUInteger elementCount,
                                 NSURL *modelRoot,
                                 ANEDiagnosticEngine *diagnostics,
                                 ANESourceRange reportRange) {
    if (!call || call.kind != ANEGraphArgumentKindCall ||
        call.callArguments.count != 1) {
        emitError(diagnostics, @"ane.model.invalid-constant-payload",
                  @"constant tensor is not a tensor<T>(payload) call",
                  reportRange);
        return nil;
    }
    ANEGraphArgument *payload = call.callArguments[0].value;
    ANEGraphArgument *blob = findCall(payload, @"BLOBFILE");
    if (blob) {
        return loadBlob(blob, packedBytesForType(type.elementType, elementCount),
                        modelRoot, diagnostics);
    }
    if (payload.kind != ANEGraphArgumentKindList ||
        payload.elements.count != elementCount) {
        emitError(diagnostics, @"ane.model.invalid-constant-payload",
                  @"constant tensor literal length does not match its shape",
                  reportRange);
        return nil;
    }
    if (type.elementType == ANEElementTypeInt32 ||
        type.elementType == ANEElementTypeUInt64 ||
        type.elementType == ANEElementTypeBool ||
        type.elementType == ANEElementTypeString ||
        type.elementType == ANEElementTypeInvalid) {
        emitError(diagnostics, @"ane.model.invalid-constant-payload",
                  @"unsupported constant tensor element type",
                  reportRange);
        return nil;
    }
    const NSUInteger packed = packedBytesForType(type.elementType, elementCount);
    NSMutableData *bytes = [NSMutableData dataWithLength:packed];
    uint8_t *out = (uint8_t *)bytes.mutableBytes;
    std::memset(out, 0, packed);
    for (NSUInteger index = 0; index < elementCount; ++index) {
        double value = 0.0;
        if (!scalarDouble(payload.elements[index], &value)) {
            emitError(diagnostics, @"ane.model.invalid-constant-payload",
                      @"constant tensor literal holds a non-numeric element",
                      payload.elements[index].range);
            return nil;
        }
        switch (type.elementType) {
            case ANEElementTypeFP16: {
                uint16_t h = fp16BitsFromFloat((float)value);
                std::memcpy(out + index * 2, &h, 2);
                break;
            }
            case ANEElementTypeFP32: {
                float f = (float)value;
                std::memcpy(out + index * 4, &f, 4);
                break;
            }
            case ANEElementTypeInt8: out[index] = (uint8_t)(int8_t)value; break;
            case ANEElementTypeUint8: out[index] = (uint8_t)value; break;
            case ANEElementTypeFp8E4M3: case ANEElementTypeFp8E5M2:
                emitError(diagnostics, @"ane.model.invalid-constant-payload",
                          @"fp8 literal tensors are not decoded on the host",
                          payload.elements[index].range);
                return nil;
            case ANEElementTypeUint1: case ANEElementTypeUint2:
            case ANEElementTypeUint3: case ANEElementTypeUint4:
            case ANEElementTypeUint6: case ANEElementTypeInt4: {
                const NSUInteger bits = type.elementType == ANEElementTypeUint1 ? 1 :
                    type.elementType == ANEElementTypeUint2 ? 2 :
                    type.elementType == ANEElementTypeUint3 ? 3 :
                    type.elementType == ANEElementTypeUint4 ||
                    type.elementType == ANEElementTypeInt4 ? 4 : 6;
                const NSUInteger bit = index * bits;
                const NSUInteger mask = (1u << bits) - 1;
                const NSUInteger code = ((NSUInteger)value) & mask;
                for (NSUInteger b = 0; b < bits; ++b)
                    if (code & (1u << b))
                        out[(bit + b) / 8] |= (uint8_t)(1u << ((bit + b) % 8));
                break;
            }
            default:
                emitError(diagnostics, @"ane.model.invalid-constant-payload",
                          @"unsupported constant tensor element type",
                          payload.elements[index].range);
                return nil;
        }
    }
    return bytes;
}

/// Resolves a `const` SSA value holding a tensor to its raw payload bytes.
static NSData *constTensorPayload(ANEGraphValue *value, NSURL *modelRoot,
                                  ANEDiagnosticEngine *diagnostics,
                                  ANESourceRange reportRange) {
    ANEGraphOperation *producer = value.producer;
    if (!producer ||
        ![producer.operationName isEqualToString:@"const"]) {
        emitError(diagnostics, @"ane.model.non-constant-weight",
                  @"weight producer is not a compile-time constant",
                  reportRange);
        return nil;
    }
    NSUInteger elementCount = 0;
    if (!tensorElementCount(value.type, &elementCount)) {
        emitError(diagnostics, @"ane.model.non-constant-weight",
                  @"constant weight is not a ranked tensor",
                  reportRange);
        return nil;
    }
    return tensorCallPayload(producer.attributes[@"val"], value.type,
                             elementCount, modelRoot, diagnostics, reportRange);
}

/// Resolves a scalar constant: an SSA `const` value or an inline
/// `fp16(...)`/`int8(...)` style attribute call.
static BOOL constantScalarDouble(ANEGraphArgument *attribute,
                                 ANEGraphValue *ssaValue, double *value) {
    if (ssaValue) {
        ANEGraphOperation *producer = ssaValue.producer;
        if (!producer ||
            ![producer.operationName isEqualToString:@"const"])
            return NO;
        return scalarDouble(producer.attributes[@"val"], value);
    }
    return scalarDouble(attribute, value);
}

/// Fetches a named constexpr operand whether the MIL spelled it as an op
/// argument (parens, an SSA `Value` operand) or an attribute (brackets).
static ANEGraphArgument *constexprArgument(ANEGraphOperation *operation,
                                           NSString *name) {
    ANEGraphArgument *argument = operation.arguments[name];
    return argument ? argument : operation.attributes[name];
}

/// Dequantizes a `constexpr_affine_dequantize` int8/uint8 payload with a
/// scalar fp16 scale and integer zero point into fp16 bytes:
/// real = scale * (code - zero_point).
static NSData *dequantizeAffine(ANEGraphOperation *operation,
                                NSUInteger elementCount,
                                NSURL *modelRoot,
                                ANEDiagnosticEngine *diagnostics) {
    ANEGraphArgument *quantized = constexprArgument(operation, @"quantized_data");
    if (!quantized) {
        emitError(diagnostics, @"ane.model.missing-quantized-data",
                  @"constexpr_affine_dequantize has no quantized_data payload",
                  operation.range);
        return nil;
    }
    ANEGraphArgument *blob = findCall(quantized, @"BLOBFILE");
    NSData *codes = nil;
    if (quantized.kind == ANEGraphArgumentKindValue && quantized.value) {
        codes = constTensorPayload(quantized.value, modelRoot, diagnostics,
                                   operation.range);
        if (codes)
            codes = [codes subdataWithRange:NSMakeRange(
                0, MIN(codes.length, packedBytesForType(
                    quantized.value.type.elementType, elementCount)))];
    } else if (blob) {
        codes = loadBlob(blob, elementCount, modelRoot, diagnostics);
    } else if (quantized.kind == ANEGraphArgumentKindCall &&
               quantized.callArguments.count == 1) {
        // tensor<T>([...]) literal form: decode through a synthetic type.
        ANEValueType *codeType = quantized.calleeValueType;
        if (!codeType || codeType.kind != ANEValueTypeKindTensor) {
            emitError(diagnostics, @"ane.model.invalid-quantized-data",
                      @"constexpr_affine_dequantize quantized_data is not a tensor",
                      operation.range);
            return nil;
        }
        codes = tensorCallPayload(quantized, codeType, elementCount,
                                  modelRoot, diagnostics, operation.range);
    }
    if (!codes || codes.length < elementCount) {
        if (!diagnostics.errorCount)
            emitError(diagnostics, @"ane.model.invalid-quantized-data",
                      @"constexpr_affine_dequantize quantized payload is short",
                      operation.range);
        return nil;
    }
    double scale = 0.0, zeroPoint = 0.0;
    ANEGraphArgument *scaleArg = constexprArgument(operation, @"scale");
    ANEGraphValue *scaleValue = scaleArg.kind == ANEGraphArgumentKindValue
        ? scaleArg.value : nil;
    if (!constantScalarDouble(scaleArg, scaleValue, &scale) || scale == 0.0) {
        emitError(diagnostics, @"ane.model.invalid-quantize-scale",
                  @"constexpr_affine_dequantize requires a nonzero scalar scale",
                  operation.range);
        return nil;
    }
    ANEGraphArgument *zpArg = constexprArgument(operation, @"zero_point");
    ANEGraphValue *zpValue = zpArg.kind == ANEGraphArgumentKindValue
        ? zpArg.value : nil;
    if (zpArg && !constantScalarDouble(zpArg, zpValue, &zeroPoint)) {
        emitError(diagnostics, @"ane.model.invalid-quantize-zero-point",
                  @"constexpr_affine_dequantize zero_point must be a scalar constant",
                  operation.range);
        return nil;
    }
    ANEElementType codeType = ANEElementTypeInvalid;
    if (quantized.kind == ANEGraphArgumentKindValue && quantized.value)
        codeType = quantized.value.type.elementType;
    else if (quantized.calleeValueType)
        codeType = quantized.calleeValueType.elementType;
    if (codeType != ANEElementTypeInt8 && codeType != ANEElementTypeUint8) {
        emitError(diagnostics, @"ane.model.invalid-quantized-data",
                  @"constexpr_affine_dequantize requires int8 or uint8 codes",
                  operation.range);
        return nil;
    }
    const BOOL signedCodes = codeType == ANEElementTypeInt8;
    NSMutableData *out = [NSMutableData dataWithLength:elementCount * 2];
    uint8_t *dst = (uint8_t *)out.mutableBytes;
    const uint8_t *src = (const uint8_t *)codes.bytes;
    for (NSUInteger index = 0; index < elementCount; ++index) {
        const double code = signedCodes ? (double)(int8_t)src[index]
                                        : (double)src[index];
        const uint16_t h = fp16BitsFromFloat(
            (float)(scale * (code - zeroPoint)));
        std::memcpy(dst + index * 2, &h, 2);
    }
    return out;
}

/// Reads one element of a raw constant tensor payload as a float.
static BOOL tensorElementAt(NSData *payload, ANEElementType type,
                            NSUInteger index, float *value) {
    const uint8_t *bytes = (const uint8_t *)payload.bytes;
    switch (type) {
        case ANEElementTypeFP16: {
            uint16_t h;
            std::memcpy(&h, bytes + index * 2, 2);
            *value = fp16ToFloat(h);
            return YES;
        }
        case ANEElementTypeFP32: {
            float f;
            std::memcpy(&f, bytes + index * 4, 4);
            *value = f;
            return YES;
        }
        case ANEElementTypeInt8: *value = (float)(int8_t)bytes[index]; return YES;
        case ANEElementTypeUint8: *value = (float)bytes[index]; return YES;
        case ANEElementTypeUint4: case ANEElementTypeInt4: {
            const NSUInteger bit = index * 4;
            const NSUInteger code = (bytes[bit / 8] >> (bit % 8)) & 0xf;
            *value = type == ANEElementTypeInt4 && (code & 8)
                ? (float)((NSInteger)code - 16) : (float)code;
            return YES;
        }
        case ANEElementTypeUint1: case ANEElementTypeUint2:
        case ANEElementTypeUint3: case ANEElementTypeUint6: {
            const NSUInteger bits = type == ANEElementTypeUint1 ? 1 :
                type == ANEElementTypeUint2 ? 2 :
                type == ANEElementTypeUint3 ? 3 : 6;
            const NSUInteger bit = index * bits;
            NSUInteger code = 0;
            for (NSUInteger b = 0; b < bits; ++b)
                if (bytes[(bit + b) / 8] & (1u << ((bit + b) % 8)))
                    code |= 1u << b;
            *value = (float)code;
            return YES;
        }
        default: return NO;
    }
}

/// Decodes `constexpr_lut_to_dense` with vector_axis = 0 (the Cout axis, the
/// only axis the ANE accepts): indices [Cout/CD, Cin, ...] x lut
/// [1..1, entries, CD] -> dense fp16 [Cout, Cin, ...].
static NSData *decodeLutToDense(ANEGraphOperation *operation,
                                NSUInteger resultElements,
                                NSURL *modelRoot,
                                ANEDiagnosticEngine *diagnostics) {
    ANEGraphArgument *indicesAttr = constexprArgument(operation, @"indices");
    ANEGraphArgument *lutAttr = constexprArgument(operation, @"lut");
    // Operands arrive either as SSA `const` values or inline
    // `tensor<T>(payload)` call arguments.
    ANEValueType *indexValueType =
        indicesAttr.kind == ANEGraphArgumentKindValue && indicesAttr.value
            ? indicesAttr.value.type : indicesAttr.calleeValueType;
    ANEValueType *lutValueType =
        lutAttr.kind == ANEGraphArgumentKindValue && lutAttr.value
            ? lutAttr.value.type : lutAttr.calleeValueType;
    if (!indexValueType || !lutValueType ||
        indexValueType.kind != ANEValueTypeKindTensor ||
        lutValueType.kind != ANEValueTypeKindTensor) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense requires const indices and lut tensors",
                  operation.range);
        return nil;
    }
    // vector_axis must name the Cout axis (0); anything else is outside the
    // hardware envelope.
    ANEGraphArgument *axisAttr = constexprArgument(operation, @"vector_axis");
    double axis = -1;
    ANEGraphValue *axisValue = axisAttr.kind == ANEGraphArgumentKindValue
        ? axisAttr.value : nil;
    if (axisAttr && !constantScalarDouble(axisAttr, axisValue, &axis)) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense vector_axis must be a scalar constant",
                  operation.range);
        return nil;
    }
    if (axisAttr && axis != 0) {
        emitError(diagnostics, @"ane.model.lut-axis-unsupported",
                  @"constexpr_lut_to_dense accepts only vector_axis = 0 (Cout)",
                  operation.range);
        return nil;
    }
    const ANEElementType indexType = indexValueType.elementType;
    NSUInteger indexBits = 0;
    switch (indexType) {
        case ANEElementTypeUint1: indexBits = 1; break;
        case ANEElementTypeUint2: indexBits = 2; break;
        case ANEElementTypeUint3: indexBits = 3; break;
        case ANEElementTypeUint4: indexBits = 4; break;
        case ANEElementTypeUint6: indexBits = 6; break;
        case ANEElementTypeUint8: indexBits = 8; break;
        default: break;
    }
    if (!indexBits) {
        emitError(diagnostics, @"ane.model.lut-index-dtype",
                  [NSString stringWithFormat:
                   @"constexpr_lut_to_dense host decode supports unsigned "
                   @"sub-byte and uint8 indices, not element type %lu",
                   (unsigned long)indexType],
                  operation.range);
        return nil;
    }
    NSArray<NSNumber *> *indexShape = indexValueType.shape;
    NSArray<NSNumber *> *lutShape = lutValueType.shape;
    const NSUInteger rank = indexShape.count;
    if (rank < 1 || lutShape.count != rank + 2) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense lut must be rank(indices) + 2",
                  operation.range);
        return nil;
    }
    for (NSUInteger i = 0; i < rank; ++i)
        if (lutShape[i].unsignedLongLongValue != 1) {
            emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                      @"constexpr_lut_to_dense lut leading dimensions must be 1",
                      operation.range);
            return nil;
        }
    const NSUInteger entries = lutShape[rank].unsignedIntegerValue;
    const NSUInteger vector = lutShape[rank + 1].unsignedIntegerValue;
    if (!entries || !vector || entries > 256 || vector > 16 ||
        entries * vector > 256) {
        emitError(diagnostics, @"ane.model.lut-envelope",
                  @"constexpr_lut_to_dense exceeds the 16-wide, 256-value LUT envelope",
                  operation.range);
        return nil;
    }
    if (entries > (1u << indexBits)) {
        emitError(diagnostics, @"ane.model.lut-envelope",
                  @"constexpr_lut_to_dense LUT entries exceed the index range",
                  operation.range);
        return nil;
    }
    NSUInteger indexCount = 0, lutCount = 0;
    if (!tensorElementCount(indexValueType, &indexCount) ||
        !tensorElementCount(lutValueType, &lutCount) ||
        lutCount != entries * vector) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense shape does not match its payload",
                  operation.range);
        return nil;
    }
    NSUInteger inner = 1;
    for (NSUInteger i = 1; i < rank; ++i)
        inner *= indexShape[i].unsignedIntegerValue;
    const NSUInteger groupCount = indexShape[0].unsignedIntegerValue;
    if (!groupCount || indexCount != groupCount * inner ||
        resultElements != groupCount * vector * inner) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense result shape does not match indices x vector",
                  operation.range);
        return nil;
    }
    NSData *indexBytes =
        indicesAttr.kind == ANEGraphArgumentKindValue && indicesAttr.value
            ? constTensorPayload(indicesAttr.value, modelRoot, diagnostics,
                                 operation.range)
            : tensorCallPayload(indicesAttr, indexValueType, indexCount,
                                modelRoot, diagnostics, operation.range);
    NSData *lutBytes =
        lutAttr.kind == ANEGraphArgumentKindValue && lutAttr.value
            ? constTensorPayload(lutAttr.value, modelRoot, diagnostics,
                                 operation.range)
            : tensorCallPayload(lutAttr, lutValueType, lutCount,
                                modelRoot, diagnostics, operation.range);
    if (!indexBytes || !lutBytes) return nil;
    if (indexBytes.length < packedBytesForType(indexType, indexCount) ||
        lutBytes.length < packedBytesForType(lutValueType.elementType, lutCount)) {
        emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                  @"constexpr_lut_to_dense payload is shorter than its shape",
                  operation.range);
        return nil;
    }
    double scale = 1.0;
    ANEGraphArgument *scaleAttr = constexprArgument(operation, @"scale");
    if (scaleAttr) {
        ANEGraphValue *scaleValue = scaleAttr.kind == ANEGraphArgumentKindValue
            ? scaleAttr.value : nil;
        if (!constantScalarDouble(scaleAttr, scaleValue, &scale)) {
            emitError(diagnostics, @"ane.model.invalid-lut-scale",
                      @"constexpr_lut_to_dense scale must be a scalar constant",
                      operation.range);
            return nil;
        }
    }
    NSMutableData *out = [NSMutableData dataWithLength:resultElements * 2];
    uint8_t *dst = (uint8_t *)out.mutableBytes;
    for (NSUInteger group = 0; group < groupCount; ++group) {
        for (NSUInteger rest = 0; rest < inner; ++rest) {
            float code = 0.0f;
            if (!tensorElementAt(indexBytes, indexType,
                                 group * inner + rest, &code)) {
                emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                          @"constexpr_lut_to_dense index decode failed",
                          operation.range);
                return nil;
            }
            const NSUInteger entry = (NSUInteger)code;
            if (entry >= entries) {
                emitError(diagnostics, @"ane.model.lut-index-range",
                          @"constexpr_lut_to_dense index exceeds the LUT entry count",
                          operation.range);
                return nil;
            }
            for (NSUInteger j = 0; j < vector; ++j) {
                float lutValue = 0.0f;
                if (!tensorElementAt(lutBytes, lutValueType.elementType,
                                     entry * vector + j, &lutValue)) {
                    emitError(diagnostics, @"ane.model.invalid-lut-to-dense",
                              @"constexpr_lut_to_dense LUT decode failed",
                              operation.range);
                    return nil;
                }
                const NSUInteger outIndex =
                    (group * vector + j) * inner + rest;
                const uint16_t h = fp16BitsFromFloat(
                    (float)(lutValue * scale));
                std::memcpy(dst + outIndex * 2, &h, 2);
            }
        }
    }
    return out;
}

@implementation ANEBlobResolver

+ (NSData *)loadConstantForOperation:(ANEGraphOperation *)operation
                        expectedBytes:(NSUInteger)expectedBytes
                             modelRoot:(NSURL *)modelRoot
                           diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSString *payload = [operation.operationName isEqualToString:@"constexpr_affine_dequantize"]
        ? @"quantized_data" : @"val";
    ANEGraphArgument *source =
        [operation.operationName hasPrefix:@"constexpr_"]
        ? constexprArgument(operation, payload) : operation.attributes[payload];
    ANEGraphArgument *blob = findCall(source, @"BLOBFILE");
    if (!blob) {
        emitError(diagnostics, @"ane.model.missing-blob-reference",
                  @"constant has no BLOBFILE payload", operation.range);
        return nil;
    }
    return loadBlob(blob, expectedBytes, modelRoot, diagnostics);
}

+ (NSData *)loadFp16ConstantForOperation:(ANEGraphOperation *)operation
                           expectedBytes:(NSUInteger)expectedBytes
                                modelRoot:(NSURL *)modelRoot
                              diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSString *name = operation.operationName;
    if ([name isEqualToString:@"constexpr_affine_dequantize"]) {
        if (expectedBytes % 2) {
            emitError(diagnostics, @"ane.model.fp16-size",
                      @"fp16 constant resolution requires an even byte count",
                      operation.range);
            return nil;
        }
        return dequantizeAffine(operation, expectedBytes / 2, modelRoot,
                                diagnostics);
    }
    if ([name isEqualToString:@"constexpr_lut_to_dense"]) {
        if (expectedBytes % 2) {
            emitError(diagnostics, @"ane.model.fp16-size",
                      @"fp16 constant resolution requires an even byte count",
                      operation.range);
            return nil;
        }
        return decodeLutToDense(operation, expectedBytes / 2, modelRoot,
                                diagnostics);
    }
    return [self loadConstantForOperation:operation
                            expectedBytes:expectedBytes
                                 modelRoot:modelRoot
                               diagnostics:diagnostics];
}
@end
