"""Run Kohaku's ConvRot exporter in its own process and release its memory."""
import runpy
from argparse import ArgumentParser

if __package__:
    from .native_location import native_script
    from .cuda_location import visible_cuda_device
else:
    from native_location import native_script
    from cuda_location import visible_cuda_device


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--cuda-device',type=int,default=0)
    p.add_argument('source')
    p.add_argument('output')
    a=p.parse_args()
    index=visible_cuda_device([a.cuda_device])
    exporter = runpy.run_path(str(native_script('export/comfy_int8.py')), run_name='kohaku_toolkit_converter')
    run = exporter['main']
    run.__globals__.update(WEIGHTS=a.source,OUT=a.output,DEVICE=f'cuda:{index}')
    run()


if __name__ == '__main__':
    main()
