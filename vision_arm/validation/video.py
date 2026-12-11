"""Bounded-memory RGB streaming to ffmpeg."""
import shutil
import subprocess

class VideoWriter:
    def __init__(self,path,fps): self.path=path;self.fps=fps;self.process=None
    def append_data(self,rgb):
        if self.process is None:
            executable=shutil.which('ffmpeg')
            if not executable:
                import imageio_ffmpeg
                executable=imageio_ffmpeg.get_ffmpeg_exe()
            h,w=rgb.shape[:2]
            self.process=subprocess.Popen([executable,'-loglevel','error','-y','-f','rawvideo','-vcodec','rawvideo','-s',f'{w}x{h}','-pix_fmt','rgb24','-r',str(self.fps),'-threads','2','-i','-','-an','-vcodec','libx264','-threads','2','-filter_threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(self.path)],stdin=subprocess.PIPE)
        self.process.stdin.write(rgb.tobytes())
    def close(self):
        if self.process:
            self.process.stdin.close()
            if self.process.wait()!=0: raise RuntimeError('ffmpeg encoding failed')
