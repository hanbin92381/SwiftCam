"""Location note for SwiftCam camera-control components.

The previous non-runtime architecture blueprint was removed during the
SwiftCam rename. The maintained implementation now lives in
``src.camera.control`` and is wired by ``src.train`` / ``src.inference``.
This note remains in DiffSynth's model package to make that ownership boundary
explicit without introducing a second implementation.
"""
