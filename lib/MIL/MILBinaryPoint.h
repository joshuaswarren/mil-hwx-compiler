#import <Foundation/Foundation.h>

#import "ANEGraphIR.h"
#import "MILSyntax.h"

NS_ASSUME_NONNULL_BEGIN

/// The accumulator binary points one MIL program asks for.
///
/// `ANEBinaryPoint = int32(B)` on the program is Apple's attribute and applies
/// to every task that uses a binary point. The same attribute on an operation
/// is this compiler's extension: it wins over the program's value for that
/// operation. Apple's compiler accepts it there and ignores it, so a request
/// that reaches no task is an error here instead of a silent loss.
@interface MILBinaryPoint : NSObject

/// nil after a diagnostic when a value is not an int32 from 4 to 31.
+ (nullable instancetype)requestFromProgram:(MILProgramSyntax *)program
                                   function:(ANEGraphFunction *)function
                                diagnostics:(ANEDiagnosticEngine *)diagnostics;

/// Whether `program` carries the attribute anywhere. For targets whose field is
/// not known.
+ (BOOL)isRequestedInProgram:(MILProgramSyntax *)program;

/// The value for `operation`: its own, else the program's, else nil for the
/// compiler default.
- (nullable NSNumber *)bitsForOperation:(ANEGraphOperation *)operation;

/// The one value for operations that become a single program. NO after a
/// diagnostic when they ask for different ones. `bits` is nil for the default.
- (BOOL)getBits:(NSNumber *_Nullable *_Nonnull)bits
    forComposedOperations:(NSArray<ANEGraphOperation *> *)operations
              diagnostics:(ANEDiagnosticEngine *)diagnostics;

/// Notes that `count` tasks of `operation` were set.
- (void)noteTasks:(NSUInteger)count forOperation:(ANEGraphOperation *)operation;

/// NO after a diagnostic when an operation's own value reached no task.
/// Warns when the program has a value and no task took that or any other. When
/// every operation overrides the program's value, there is no warning.
- (BOOL)verifyWithDiagnostics:(ANEDiagnosticEngine *)diagnostics;

@end

NS_ASSUME_NONNULL_END
