#import <Foundation/Foundation.h>

#import "ANEDiagnostic.h"
#import "ANEGraphIR.h"

NS_ASSUME_NONNULL_BEGIN

@interface ANEBlobResolver : NSObject
+ (nullable NSData *)loadConstantForOperation:(ANEGraphOperation *)operation
                                expectedBytes:(NSUInteger)expectedBytes
                                     modelRoot:(NSURL *)modelRoot
                                   diagnostics:(ANEDiagnosticEngine *)diagnostics;
/// Resolves a constant weight producer to dense little-endian fp16 bytes.
/// `const` producers return their raw payload unchanged; the compile-time
/// `constexpr_affine_dequantize` (int8/uint8 codes, scalar scale and zero
/// point) and `constexpr_lut_to_dense` (Pal=N index tensor x LUT, vector_axis
/// = Cout) producers are decoded on the host to the fp16 form the parity
/// encoders consume.
+ (nullable NSData *)loadFp16ConstantForOperation:(ANEGraphOperation *)operation
                                   expectedBytes:(NSUInteger)expectedBytes
                                        modelRoot:(NSURL *)modelRoot
                                      diagnostics:(ANEDiagnosticEngine *)diagnostics;
@end

NS_ASSUME_NONNULL_END
