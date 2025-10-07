import Metal
from Foundation import NSURL
import ctypes
import numpy as np

# in order to debug, the METAL_CAPTURE_ENABLED=1 needs to be set in
# the environment.
def compiled(kernel,constants):
    gpu = Metal.MTLCreateSystemDefaultDevice()
    opts = Metal.MTLCompileOptions()
    opts.setPreprocessorMacros_(constants)
    lib,err = gpu.newLibraryWithSource_options_error_(kernel,opts,None)
    assert err is None, str(err)
    def function(name):
        pipeline = lib.newFunctionWithName_(name)
        pipeline,err = gpu.newComputePipelineStateWithFunction_error_(pipeline,None)
        assert err is None, str(err)
        queue = gpu.newCommandQueue()
        calls = 0
        def call(gridShape,threadShape,debug,*args):
            nonlocal calls
            args = [gpu.newBufferWithBytes_length_options_(
                        arg.tobytes(),
                        arg.nbytes,
                        Metal.MTLResourceStorageModeShared
                    ) if isinstance(arg,np.ndarray) else arg for arg in args]
            calls += 1
            if debug:
                captureManager = Metal.MTLCaptureManager.sharedCaptureManager()
                captureDesc = Metal.MTLCaptureDescriptor()
                captureDesc.setCaptureObject_(gpu)
                captureDesc.setDestination_(Metal.MTLCaptureDestinationGPUTraceDocument)
                captureDesc.setOutputURL_(NSURL.fileURLWithPath_(f'captures/{kernelfile.split("/")[1]}_{calls}.gputrace'))
                ok, err = captureManager.startCaptureWithDescriptor_error_(captureDesc,None)
                assert ok, str(err)
            buffer = queue.commandBuffer()
            encoder = buffer.computeCommandEncoder()
            encoder.setComputePipelineState_(pipeline)
            smem = []
            for i,arg in enumerate(args):
                if isinstance(arg,Metal.AGXG14GFamilyBuffer) or (debug and isinstance(arg,Metal.CaptureMTLBuffer)):
                    smem += [arg]
                    encoder.setBuffer_offset_atIndex_(arg,0,i)
                else:
                    encoder.setBytes_length_atIndex_(arg, ctypes.sizeof(arg), i)
            encoder.dispatchThreads_threadsPerThreadgroup_(
                Metal.MTLSizeMake(*gridShape(
                    pipeline.threadExecutionWidth(),
                    pipeline.maxTotalThreadsPerThreadgroup(),
                )),
                Metal.MTLSizeMake(*threadShape(
                    pipeline.threadExecutionWidth(),
                    pipeline.maxTotalThreadsPerThreadgroup(),
                )),
            )
            encoder.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
            if debug:
                captureManager.stopCapture()
            time = buffer.GPUEndTime() - buffer.GPUStartTime()
            return smem,time
        return call
    return function
