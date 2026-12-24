#import "MILBinaryPoint.h"

#include <cstdlib>

static NSString *const attributeName = @"ANEBinaryPoint";
static const long long minimumBits = 4, maximumBits = 31;

static NSNumber *integerText(NSString *text) {
    const char *start = text.UTF8String;
    if (!start || !*start) return nil;
    char *end = nullptr;
    const long long value = std::strtoll(start, &end, 10);
    return *end || value < minimumBits || value > maximumBits ? nil : @(value);
}

static NSNumber *bitsFromExpression(MILExpressionSyntax *expression) {
    if (expression.kind != MILExpressionKindCall || expression.arguments.count != 1 ||
        ![expression.calleeName ?: expression.calleeType.name isEqualToString:@"int32"])
        return nil;
    MILExpressionSyntax *value = expression.arguments[0].value;
    return value.kind == MILExpressionKindInteger ? integerText(value.atom) : nil;
}

static NSNumber *bitsFromArgument(ANEGraphArgument *argument) {
    if (argument.kind != ANEGraphArgumentKindCall || argument.callArguments.count != 1 ||
        ![argument.calleeName isEqualToString:@"int32"])
        return nil;
    ANEGraphArgument *value = argument.callArguments[0].value;
    return value.kind == ANEGraphArgumentKindInteger ? integerText(value.text) : nil;
}

static BOOL fail(ANEDiagnosticEngine *diagnostics, NSString *code, NSString *message,
                 ANESourceRange range) {
    [diagnostics emitSeverity:ANEDiagnosticSeverityError code:code message:message
                        range:range];
    return NO;
}

/// Operations whose accumulator the attribute is about. Others follow the
/// program they are composed into.
static BOOL accumulates(ANEGraphOperation *operation) {
    return [@[@"matmul", @"linear", @"conv"] containsObject:operation.operationName];
}

@implementation MILBinaryPoint {
    NSNumber *_programBits;
    ANESourceRange _programRange;
    NSUInteger _programTasks;
    NSArray<ANEGraphOperation *> *_requests;
    /// Attribute arguments that reached a task. Lowering rewrites operations but
    /// keeps their attribute objects, so the argument identifies the request.
    NSMutableSet<NSValue *> *_reached;
}

static NSValue *identity(ANEGraphOperation *operation) {
    return [NSValue valueWithNonretainedObject:operation.attributes[attributeName]];
}

+ (BOOL)isRequestedInProgram:(MILProgramSyntax *)program {
    for (MILArgumentSyntax *attribute in program.attributes)
        if ([attribute.name isEqualToString:attributeName]) return YES;
    for (MILFunctionSyntax *function in program.functions)
        for (MILOperationSyntax *operation in function.operations)
            for (MILArgumentSyntax *attribute in operation.attributes)
                if ([attribute.name isEqualToString:attributeName]) return YES;
    return NO;
}

+ (instancetype)requestFromProgram:(MILProgramSyntax *)program
                          function:(ANEGraphFunction *)function
                       diagnostics:(ANEDiagnosticEngine *)diagnostics {
    NSString *invalid = @"ANEBinaryPoint must be int32 from 4 to 31";
    MILBinaryPoint *request = [[MILBinaryPoint alloc] init];
    request->_reached = [NSMutableSet set];
    for (MILArgumentSyntax *attribute in program.attributes) {
        if (![attribute.name isEqualToString:attributeName]) continue;
        NSNumber *bits = bitsFromExpression(attribute.value);
        if (!bits || request->_programBits) {
            fail(diagnostics, @"mil.binary-point.invalid",
                 bits ? @"ANEBinaryPoint is given twice" : invalid, attribute.value.range);
            return nil;
        }
        request->_programBits = bits;
        request->_programRange = attribute.value.range;
    }
    NSMutableArray<ANEGraphOperation *> *requests = [NSMutableArray array];
    for (ANEGraphOperation *operation in function.operations) {
        ANEGraphArgument *argument = operation.attributes[attributeName];
        if (!argument) continue;
        if (!bitsFromArgument(argument)) {
            fail(diagnostics, @"mil.binary-point.invalid", invalid, operation.range);
            return nil;
        }
        [requests addObject:operation];
    }
    request->_requests = requests;
    return request;
}

- (NSNumber *)bitsForOperation:(ANEGraphOperation *)operation {
    ANEGraphArgument *argument = operation.attributes[attributeName];
    return argument ? bitsFromArgument(argument) : _programBits;
}

- (BOOL)getBits:(NSNumber **)bits
    forComposedOperations:(NSArray<ANEGraphOperation *> *)operations
              diagnostics:(ANEDiagnosticEngine *)diagnostics {
    BOOL decided = NO;
    NSNumber *value = nil;
    for (ANEGraphOperation *operation in operations) {
        if (!operation.attributes[attributeName] && !accumulates(operation)) continue;
        NSNumber *own = [self bitsForOperation:operation];
        if (decided && own != value && ![own isEqualToNumber:value ?: @0])
            return fail(diagnostics, @"mil.binary-point.mixed-composition",
                @"operations composed into one program need one ANEBinaryPoint; "
                @"use --schedule per-op for separate values", operation.range);
        decided = YES;
        value = own;
    }
    *bits = decided ? value : _programBits;
    return YES;
}

- (void)noteTasks:(NSUInteger)count forOperation:(ANEGraphOperation *)operation {
    if (!count) return;
    if (operation.attributes[attributeName]) [_reached addObject:identity(operation)];
    else _programTasks += count;
}

- (BOOL)verifyWithDiagnostics:(ANEDiagnosticEngine *)diagnostics {
    for (ANEGraphOperation *operation in _requests)
        if (![_reached containsObject:identity(operation)])
            return fail(diagnostics, @"mil.binary-point.not-applied",
                [NSString stringWithFormat:
                    @"no task of '%@' uses an accumulator binary point, so its "
                    @"ANEBinaryPoint would be lost", operation.operationName],
                operation.range);
    if (_programBits && !_programTasks && !_reached.count)
        [diagnostics emitSeverity:ANEDiagnosticSeverityWarning
                             code:@"mil.binary-point.unused"
                          message:@"no task uses the program's ANEBinaryPoint"
                            range:_programRange];
    return YES;
}

@end
