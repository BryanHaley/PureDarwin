// MetalFX.m - MetalFX's descriptor classes with no scalers behind them: supportsDevice: is NO and the new...
// methods return nil, so apps take their own fallback
// Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
#import <Foundation/Foundation.h>

@interface MTLFXSpatialScalerDescriptor : NSObject
@property (nonatomic) NSUInteger colorTextureFormat, outputTextureFormat;
@property (nonatomic) NSUInteger inputWidth, inputHeight, outputWidth, outputHeight;
@property (nonatomic) NSInteger colorProcessingMode;
@end

@implementation MTLFXSpatialScalerDescriptor
+ (BOOL)supportsDevice:(id)device { return NO; }
+ (BOOL)supportsMetal4FX:(id)device { return NO; }
- (id)newSpatialScalerWithDevice:(id)device { return nil; }
- (id)newSpatialScalerWithDevice:(id)device compiler:(id)compiler { return nil; }
@end

@interface MTLFXTemporalScalerDescriptor : NSObject
@property (nonatomic) NSUInteger colorTextureFormat, depthTextureFormat, motionTextureFormat, outputTextureFormat;
@property (nonatomic) NSUInteger reactiveMaskTextureFormat;
@property (nonatomic) NSUInteger inputWidth, inputHeight, outputWidth, outputHeight;
@property (nonatomic, getter=isAutoExposureEnabled) BOOL autoExposureEnabled;
@property (nonatomic) BOOL requiresSynchronousInitialization;
@property (nonatomic, getter=isInputContentPropertiesEnabled) BOOL inputContentPropertiesEnabled;
@property (nonatomic, getter=isOutputResolutionMotionVectorsEnabled) BOOL outputResolutionMotionVectorsEnabled;
@property (nonatomic, getter=isJitteredMotionVectorsEnabled) BOOL jitteredMotionVectorsEnabled;
@property (nonatomic, getter=isReactiveMaskTextureEnabled) BOOL reactiveMaskTextureEnabled;
@property (nonatomic) float inputContentMinScale, inputContentMaxScale;
@end

@implementation MTLFXTemporalScalerDescriptor
+ (BOOL)supportsDevice:(id)device { return NO; }
+ (BOOL)supportsMetal4FX:(id)device { return NO; }
+ (float)supportedInputContentMinScaleForDevice:(id)device { return 1; }
+ (float)supportedInputContentMaxScaleForDevice:(id)device { return 1; }
- (id)newTemporalScalerWithDevice:(id)device { return nil; }
- (id)newTemporalScalerWithDevice:(id)device compiler:(id)compiler { return nil; }
@end

@interface MTLFXTemporalDenoisedScalerDescriptor : NSObject
@end

@implementation MTLFXTemporalDenoisedScalerDescriptor
+ (BOOL)supportsDevice:(id)device { return NO; }
+ (BOOL)supportsMetal4FX:(id)device { return NO; }
- (id)newTemporalDenoisedScalerWithDevice:(id)device { return nil; }
- (id)newTemporalDenoisedScalerWithDevice:(id)device compiler:(id)compiler { return nil; }
@end

@interface MTLFXFrameInterpolatorDescriptor : NSObject
@end

@implementation MTLFXFrameInterpolatorDescriptor
+ (BOOL)supportsDevice:(id)device { return NO; }
+ (BOOL)supportsMetal4FX:(id)device { return NO; }
- (id)newFrameInterpolatorWithDevice:(id)device { return nil; }
- (id)newFrameInterpolatorWithDevice:(id)device compiler:(id)compiler { return nil; }
@end
