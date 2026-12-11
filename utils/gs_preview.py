"""Live window for a GS camera during video evaluation."""
import warnings


class GSPreview:
    def __init__(self, camera_name):
        self.camera_name = camera_name
        self._root = None
        self._photo = None

    @property
    def is_open(self):
        return self._root is not None

    def __enter__(self):
        try:
            from tkinter import Label, TclError, Tk
            from PIL import Image, ImageTk
        except ImportError:
            warnings.warn("video.render_GS requires Tkinter for the preview window.", RuntimeWarning, stacklevel=2)
            return self
        try:
            self._root = Tk()
        except TclError as exc:
            warnings.warn(f"Cannot open the GS preview: {exc}", RuntimeWarning, stacklevel=2)
            return self
        try:
            self._root.title(f"GS Playground | {self.camera_name}")
            self._root.protocol("WM_DELETE_WINDOW", self.close)
            self._label = Label(self._root, borderwidth=0, highlightthickness=0)
            self._label.pack()
            self._make_image = Image.fromarray
            self._photo_type = ImageTk.PhotoImage
        except BaseException:
            self.close()
            raise
        return self

    def update(self, rgb, state):
        if self._root is None:
            return
        image = self._make_image(rgb.numpy())
        if self._photo is None:
            self._photo = self._photo_type(image, master=self._root)
            self._label.configure(image=self._photo)
        else:
            self._photo.paste(image)
        self._root.title(f"GS Playground | {self.camera_name} | step {state.step_count} | {state.simulation_time:.2f} s")
        self._root.update()

    def close(self):
        if self._root is not None:
            root, self._root = self._root, None
            self._photo = None
            root.destroy()

    def __exit__(self, *_):
        self.close()
