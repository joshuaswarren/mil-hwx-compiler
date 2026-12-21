#import "ANEGraphVerifier.h"

#include <cmath>
#include <cstdlib>

@implementation ANEGraphVerifier

+ (void)emit:(ANEDiagnosticEngine *)diagnostics
        code:(NSString *)code
     message:(NSString *)message
   operation:(ANEGraphOperation *)operation {
    [diagnostics emitSeverity:ANEDiagnosticSeverityError code:code
                      message:message range:operation.range];
}

+ (NSNumber *)integerConstantForValue:(ANEGraphValue *)value {
    if (value.type.kind != ANEValueTypeKindTensor ||
        value.type.elementType != ANEElementTypeInt32 ||
        value.type.shape.count != 0)
        return nil;
    ANEGraphOperation *producer = value.producer;
    if (![producer.operationName isEqualToString:@"const"] ||
        producer.results.count != 1)
        return nil;
    ANEGraphArgument *argument = producer.attributes[@"val"];
    if (argument.kind != ANEGraphArgumentKindCall ||
        argument.callArguments.count != 1 ||
        ![argument.calleeValueType isEqualToValueType:value.type])
        return nil;
    argument = argument.callArguments[0].value;
    if (argument.kind != ANEGraphArgumentKindInteger) return nil;
    return @(argument.text.longLongValue);
}

+ (BOOL)verifyUnarySameType:(ANEGraphOperation *)operation
                 diagnostics:(ANEDiagnosticEngine *)diagnostics
                        code:(NSString *)code {
    ANEGraphArgument *input = operation.operands[@"x"];
    ANEGraphValue *result = operation.results[0];
    if (!input || ![result.type isEqualToValueType:input.value.type]) {
        [self emit:diagnostics code:code
           message:[NSString stringWithFormat:
              @"%@ input and result types must match", operation.operationName]
         operation:operation];
        return NO;
    }
    return YES;
}

+ (BOOL)verifySplit:(ANEGraphOperation *)operation
        diagnostics:(ANEDiagnosticEngine *)diagnostics {
    ANEGraphValue *input = operation.operands[@"x"].value;
    NSNumber *axisValue = [self integerConstantForValue:
        operation.operands[@"axis"].value];
    NSNumber *countValue = [self integerConstantForValue:
        operation.operands[@"num_splits"].value];
    if (!input || !axisValue || !countValue) {
        [self emit:diagnostics code:@"ane.verify.split-constant-parameters"
            message:@"split requires x plus constant axis and num_splits values"
          operation:operation];
        return NO;
    }
    NSInteger count = countValue.integerValue;
    if (count <= 0 || operation.results.count != (NSUInteger)count) {
        [self emit:diagnostics code:@"ane.verify.split-result-arity"
            message:[NSString stringWithFormat:
                @"split declares %lu results for num_splits %ld",
                (unsigned long)operation.results.count, (long)count]
          operation:operation];
        return NO;
    }
    if (input.type.kind != ANEValueTypeKindTensor || input.type.shape.count == 0) {
        [self emit:diagnostics code:@"ane.verify.split-type"
            message:@"split requires a ranked tensor input" operation:operation];
        return NO;
    }
    NSInteger rank = input.type.shape.count;
    NSInteger axis = axisValue.integerValue;
    if (axis < 0) axis += rank;
    if (axis < 0 || axis >= rank) {
        [self emit:diagnostics code:@"ane.verify.split-axis"
            message:@"split axis is outside the input rank" operation:operation];
        return NO;
    }
    NSInteger dimension = input.type.shape[(NSUInteger)axis].integerValue;
    if (dimension <= 0 || dimension % count != 0) {
        [self emit:diagnostics code:@"ane.verify.split-shape"
            message:@"split dimension must be positive and divisible by num_splits"
          operation:operation];
        return NO;
    }
    NSMutableArray<NSNumber *> *shape = [input.type.shape mutableCopy];
    shape[(NSUInteger)axis] = @(dimension / count);
    ANEValueType *expected = [[ANEValueType alloc]
        initWithKind:ANEValueTypeKindTensor
         elementType:input.type.elementType shape:shape];
    for (ANEGraphValue *result in operation.results) {
        if (![result.type isEqualToValueType:expected]) {
            [self emit:diagnostics code:@"ane.verify.split-shape"
                message:@"split result types must match the ordered partition shape"
              operation:operation];
            return NO;
        }
    }
    return YES;
}

+ (BOOL)verifyOperation:(ANEGraphOperation *)operation
             diagnostics:(ANEDiagnosticEngine *)diagnostics {
    if (operation.results.count == 0) {
        [self emit:diagnostics code:@"ane.verify.result-arity"
            message:@"operation must define at least one result"
          operation:operation];
        return NO;
    }
    for (ANEGraphValue *result in operation.results) {
        if (result.producer != operation) {
            [self emit:diagnostics code:@"ane.verify.bad-producer"
                message:@"result does not point to its defining operation"
              operation:operation];
            return NO;
        }
    }
    NSString *name = operation.operationName;
    if ([name isEqualToString:@"split"])
        return [self verifySplit:operation diagnostics:diagnostics];
    if (operation.results.count != 1) {
        [self emit:diagnostics code:@"ane.verify.result-arity"
            message:[NSString stringWithFormat:
                @"%@ requires exactly one result", name]
          operation:operation];
        return NO;
    }
    ANEGraphValue *result = operation.results[0];
    if ([name isEqualToString:@"relu"])
        return [self verifyUnarySameType:operation diagnostics:diagnostics
                                    code:@"ane.verify.relu-type"];
    if ([name isEqualToString:@"softmax"] ||
        [name isEqualToString:@"dequantize"] ||
        [name isEqualToString:@"quantize"]) {
        ANEGraphArgument *input = operation.operands[@"x"] ?:
                                  operation.operands[@"input"];
        if (!input) {
            [self emit:diagnostics code:@"ane.verify.missing-input"
                message:[NSString stringWithFormat:@"%@ requires an input", name]
              operation:operation];
            return NO;
        }
        if ([name isEqualToString:@"softmax"] &&
            ![result.type isEqualToValueType:input.value.type]) {
            [self emit:diagnostics code:@"ane.verify.softmax-type"
                message:@"softmax input and result types must match"
              operation:operation];
            return NO;
        }
        if ([name isEqualToString:@"quantize"] &&
            (input.value.type.elementType != ANEElementTypeFP16 ||
             (result.type.elementType != ANEElementTypeInt8 &&
              result.type.elementType != ANEElementTypeUint8 &&
              result.type.elementType != ANEElementTypeFp8E4M3 &&
              result.type.elementType != ANEElementTypeFp8E5M2))) {
            [self emit:diagnostics code:@"ane.verify.quantize-type"
                message:@"quantize path requires fp16 to int8, uint8, fp8e4m3fn, or fp8e5m2"
              operation:operation];
            return NO;
        }
        if ([name isEqualToString:@"dequantize"] &&
            (result.type.elementType != ANEElementTypeFP16 ||
             (input.value.type.elementType != ANEElementTypeInt8 &&
              input.value.type.elementType != ANEElementTypeUint8 &&
              input.value.type.elementType != ANEElementTypeFp8E4M3 &&
              input.value.type.elementType != ANEElementTypeFp8E5M2))) {
            [self emit:diagnostics code:@"ane.verify.dequantize-type"
                message:@"dequantize path requires int8, uint8, fp8e4m3fn, or fp8e5m2 to fp16"
              operation:operation];
            return NO;
        }
    }
    if ([name isEqualToString:@"conv"]) {
        ANEGraphValue *input = operation.operands[@"x"].value;
        ANEGraphValue *weight = operation.operands[@"weight"].value;
        if (!input || !weight || input.type.kind != ANEValueTypeKindTensor ||
            weight.type.kind != ANEValueTypeKindTensor ||
            input.type.elementType != ANEElementTypeFP16 ||
            weight.type.elementType != ANEElementTypeFP16 ||
            result.type.elementType != ANEElementTypeFP16) {
            [self emit:diagnostics code:@"ane.verify.conv-type"
                message:@"initial convolution path requires fp16 tensors"
              operation:operation];
            return NO;
        }
    }
    return YES;
}

/// Resolves a `const` SSA value's `val` attribute to a string literal
/// (`string("...")` call or bare string).
+ (NSString *)stringConstantForValue:(ANEGraphValue *)value {
    if (!value || value.type.kind != ANEValueTypeKindScalar ||
        value.type.elementType != ANEElementTypeString ||
        ![value.producer.operationName isEqualToString:@"const"] ||
        value.producer.results.count != 1)
        return nil;
    ANEGraphArgument *val = value.producer.attributes[@"val"];
    if (val.kind == ANEGraphArgumentKindCall &&
        [val.calleeName isEqualToString:@"string"] &&
        val.callArguments.count == 1)
        val = val.callArguments[0].value;
    return val.kind == ANEGraphArgumentKindString ? val.text : nil;
}

/// Resolves a scalar `const` SSA value (`fp16(...)`, `int8(...)`, `int32(...)`
/// or a bare numeric literal) to a double.
+ (NSNumber *)scalarConstantForValue:(ANEGraphValue *)value {
    if (!value || value.type.kind != ANEValueTypeKindScalar ||
        ![value.producer.operationName isEqualToString:@"const"] ||
        value.producer.results.count != 1)
        return nil;
    ANEGraphArgument *val = value.producer.attributes[@"val"];
    if (val.kind == ANEGraphArgumentKindCall && val.callArguments.count == 1)
        val = val.callArguments[0].value;
    if (val.kind != ANEGraphArgumentKindInteger &&
        val.kind != ANEGraphArgumentKindFloatingPoint)
        return nil;
    const char *text = val.text.UTF8String;
    if (!text) return nil;
    char *end = nullptr;
    double parsed = strtod(text, &end);
    if (end == text || *end || !std::isfinite(parsed)) return nil;
    return @(parsed);
}

/// Resolves an operand/attribute that may be an SSA `const` value or an
/// inline scalar literal to a double.
+ (NSNumber *)scalarConstantForArgument:(ANEGraphArgument *)argument
                              value:(nullable ANEGraphValue *)value {
    if (value) return [self scalarConstantForValue:value];
    if (!argument) return nil;
    if (argument.kind == ANEGraphArgumentKindCall &&
        argument.callArguments.count == 1)
        argument = argument.callArguments[0].value;
    if (argument.kind != ANEGraphArgumentKindInteger &&
        argument.kind != ANEGraphArgumentKindFloatingPoint)
        return nil;
    const char *text = argument.text.UTF8String;
    if (!text) return nil;
    char *end = nullptr;
    double parsed = strtod(text, &end);
    if (end == text || *end || !std::isfinite(parsed)) return nil;
    return @(parsed);
}

static ANEElementType quantizedElementTypeForName(NSString *name) {
    if ([name isEqualToString:@"int8"]) return ANEElementTypeInt8;
    if ([name isEqualToString:@"uint8"]) return ANEElementTypeUint8;
    if ([name isEqualToString:@"fp8e4m3fn"] ||
        [name isEqualToString:@"fp8e4m3"]) return ANEElementTypeFp8E4M3;
    if ([name isEqualToString:@"fp8e5m2"]) return ANEElementTypeFp8E5M2;
    return ANEElementTypeInvalid;
}

/// 8-bit fusion rules measured on the ANE ( Workbook #224 / anemll HWX
/// findings): a quantize/dequantize pair on a matmul/conv operand fuses into
/// the consumer only for int8/uint8 with zero point 0 and a constant scale,
/// or fp8e4m3fn with a constant scale whose dequantized operand values stay
/// at or below 64 (the e4m3 code range tops out at 448). fp8e5m2 compiles but
/// crashes the call, a -128 zero point or a minval clamp breaks fusion into
/// explicit conversion tasks, and a runtime scale rejects the program.
+ (BOOL)verifyQuantizedFusion:(ANEGraphFunction *)function
                   diagnostics:(ANEDiagnosticEngine *)diagnostics {
    for (ANEGraphOperation *consumer in function.operations) {
        NSString *consumerName = consumer.operationName;
        if (![consumerName isEqualToString:@"matmul"] &&
            ![consumerName isEqualToString:@"linear"] &&
            ![consumerName isEqualToString:@"conv"])
            continue;
        NSMutableArray<ANEGraphArgument *> *operands =
            [NSMutableArray array];
        for (ANEGraphArgument *operand in consumer.operands.allValues)
            [operands addObject:operand];
        for (ANEGraphArgument *operand in operands) {
            ANEGraphValue *value = operand.value;
            ANEGraphOperation *producer = value.producer;
            if (!producer) continue;
            ANEGraphOperation *quantize = nil;
            ANEGraphOperation *dequantize = nil;
            if ([producer.operationName isEqualToString:@"dequantize"]) {
                dequantize = producer;
                ANEGraphArgument *innerArg = dequantize.operands[@"x"] ?:
                                             dequantize.operands[@"input"];
                ANEGraphValue *inner = innerArg.value;
                if (inner &&
                    [inner.producer.operationName isEqualToString:@"quantize"])
                    quantize = inner.producer;
            } else if ([producer.operationName isEqualToString:@"quantize"]) {
                quantize = producer;
            } else {
                continue;
            }
            if (!quantize) continue;
            ANEGraphArgument *(^named)(ANEGraphOperation *, NSString *) =
                ^ANEGraphArgument *(ANEGraphOperation *op, NSString *key) {
                    ANEGraphArgument *argument = op.arguments[key];
                    return argument ? argument : op.attributes[key];
                };
            ANEGraphArgument *dtypeArg = named(quantize, @"output_dtype");
            NSString *dtypeName = [self stringConstantForValue:dtypeArg.value];
            if (!dtypeName && dtypeArg.kind == ANEGraphArgumentKindCall &&
                [dtypeArg.calleeName isEqualToString:@"string"] &&
                dtypeArg.callArguments.count == 1)
                dtypeName = dtypeArg.callArguments[0].value.text;
            ANEElementType dtype = quantizedElementTypeForName(dtypeName);
            if (dtype == ANEElementTypeInvalid ||
                dtype != quantize.results[0].type.elementType) {
                [self emit:diagnostics code:@"ane.verify.quantize-dtype"
                    message:@"8-bit fusion requires output_dtype int8, uint8, fp8e4m3fn, or fp8e5m2 matching the result type"
                  operation:quantize];
                return NO;
            }
            if (dtype == ANEElementTypeFp8E5M2) {
                [self emit:diagnostics code:@"ane.verify.fp8-e5m2"
                    message:@"fp8e5m2 quantize/dequantize pairs compile but crash the ANE call; use fp8e4m3fn"
                  operation:quantize];
                return NO;
            }
            // A nonzero zero point (the -128/minval spelling included) or a
            // minval clamp breaks HWX fusion into explicit fp16 conversion.
            ANEGraphArgument *zpArg = named(quantize, @"zero_point");
            NSNumber *zp = [self scalarConstantForArgument:zpArg
                value:zpArg.kind == ANEGraphArgumentKindValue ? zpArg.value : nil];
            if (zp && zp.longLongValue != 0) {
                [self emit:diagnostics code:@"ane.verify.quant-fusion-zero-point"
                    message:[NSString stringWithFormat:
                        @"quantize zero_point %lld breaks HWX fusion (only zero point 0 fuses)",
                        zp.longLongValue]
                  operation:quantize];
                return NO;
            }
            if (named(quantize, @"minval")) {
                [self emit:diagnostics code:@"ane.verify.quant-fusion-minval"
                    message:@"a minval-clamped quantize breaks HWX fusion into explicit fp16 conversion"
                  operation:quantize];
                return NO;
            }
            ANEGraphArgument *qScaleArg = named(quantize, @"scale");
            NSNumber *qScale = [self scalarConstantForArgument:qScaleArg
                value:qScaleArg.kind == ANEGraphArgumentKindValue ? qScaleArg.value : nil];
            ANEGraphArgument *dScaleArg = dequantize
                ? named(dequantize, @"scale") : nil;
            NSNumber *dScale = dScaleArg
                ? [self scalarConstantForArgument:dScaleArg
                    value:dScaleArg.kind == ANEGraphArgumentKindValue ? dScaleArg.value : nil]
                : nil;
            if (!qScale || (dequantize && !dScale) ||
                qScale.doubleValue <= 0 ||
                (dScale && dScale.doubleValue <= 0)) {
                [self emit:diagnostics code:@"ane.verify.quant-fusion-scale"
                    message:@"8-bit fusion requires a positive constant scale on both quantize and dequantize"
                  operation:quantize];
                return NO;
            }
            if (dtype == ANEElementTypeFp8E4M3 && dequantize &&
                dScale.doubleValue * 448.0 > 64.0) {
                [self emit:diagnostics code:@"ane.verify.fp8-e4m3-range"
                    message:@"fp8e4m3 fusion keeps operand values at or below 64; the dequantize scale must satisfy scale * 448 <= 64"
                  operation:dequantize];
                return NO;
            }
        }
    }
    return YES;
}

+ (BOOL)verifyModule:(ANEGraphModule *)module
          diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSSet<NSString *> *versions = [NSSet setWithArray:@[@"1", @"1.3"]];
    if (![versions containsObject:module.version]) {
        [diagnostics emitSeverity:ANEDiagnosticSeverityError
            code:@"ane.verify.unsupported-program-version"
            message:[NSString stringWithFormat:
                @"unsupported MIL program version '%@'", module.version]
            range:ANESourceRangeMake(ANESourceLocationMake(0, 1, 1),
                                     ANESourceLocationMake(0, 1, 1))];
        return NO;
    }
    if (module.functions.count == 0) {
        [diagnostics emitSeverity:ANEDiagnosticSeverityError
            code:@"ane.verify.empty-module" message:@"module has no functions"
            range:ANESourceRangeMake(ANESourceLocationMake(0, 1, 1),
                                     ANESourceLocationMake(0, 1, 1))];
        return NO;
    }
    NSString *expectedOpset = [module.version isEqualToString:@"1"]
        ? @"CoreML8" : @"ios18";
    for (ANEGraphFunction *function in module.functions) {
        if (![function.opset isEqualToString:expectedOpset]) {
            [diagnostics emitSeverity:ANEDiagnosticSeverityError
                code:@"ane.verify.unsupported-opset"
                message:[NSString stringWithFormat:
                    @"unsupported opset '%@' for program version %@",
                    function.opset, module.version]
                range:ANESourceRangeMake(ANESourceLocationMake(0, 1, 1),
                                         ANESourceLocationMake(0, 1, 1))];
            return NO;
        }
        for (ANEGraphOperation *operation in function.operations)
            if (![self verifyOperation:operation diagnostics:diagnostics])
                return NO;
        if (![self verifyQuantizedFusion:function diagnostics:diagnostics])
            return NO;
    }
    return YES;
}

@end
