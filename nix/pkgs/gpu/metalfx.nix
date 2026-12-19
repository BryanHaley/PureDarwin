# Copyright (c) 2026 The PureDarwin Project, SPDX-License-Identifier: MPL-2.0 OR BSD-2-Clause
{ stdenv
, lib
, darwinCrossToolchain
, nativeLd
, appleSdk
, libSystem
, libobjc
, corefoundation
, foundation
, src
, targetTriple ? "x86_64-apple-darwin20.4"
}:

# MetalFX: its descriptor classes, reporting no scalers on any device, so apps that link it load and use their fallback
let
  fw = "/System/Library/Frameworks";
in
stdenv.mkDerivation {
  pname = "puredarwin-metalfx";
  version = "0.1";

  inherit src;
  dontUnpack = true;

  buildPhase = ''
    runHook preBuild
    CC=${darwinCrossToolchain}/bin/${targetTriple}-clang
    SDK=${appleSdk}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
    $CC -isysroot $SDK -mmacosx-version-min=26.5 -O2 -Wall -fno-objc-arc -x objective-c \
      -I${libSystem}/usr/include -I${libobjc}/usr/include -I${corefoundation}/include -I${foundation}/usr/include \
      -c $src/MetalFX.m -o MetalFX.o
    $CC -isysroot $SDK -mmacosx-version-min=26.5 -fuse-ld=${nativeLd}/bin/ld -nostdlib -dynamiclib \
      -Wl,-dylib_file,/usr/lib/system/libdyld.dylib:${libSystem}/usr/lib/system/libdyld.dylib \
      -Wl,-platform_version,macos,26.5,26.5 \
      -install_name ${fw}/MetalFX.framework/Versions/A/MetalFX -compatibility_version 1 -current_version 1 \
      -L${libSystem}/usr/lib -L${libobjc}/usr/lib -L${foundation}/usr/lib \
      MetalFX.o -lFoundation -lobjc -lSystem -o MetalFX
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    F=$out${fw}/MetalFX.framework
    install -Dm755 MetalFX $F/Versions/A/MetalFX
    ln -s A $F/Versions/Current
    ln -s Versions/Current/MetalFX $F/MetalFX
    runHook postInstall
  '';

  dontFixup = true;

  meta = {
    description = "A MetalFX stub for PureDarwin";
    platforms = lib.platforms.unix;
  };
}
