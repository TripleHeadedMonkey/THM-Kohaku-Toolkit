"""Use the image's existing alpha channel; no guessed semantic mask."""

def build_mask_provider():
    def mask(pixels,caption):
        if "A" not in pixels.getbands():
            return None
        alpha=pixels.getchannel("A")
        if alpha.getextrema() in ((0,0),(255,255)):
            return None
        return alpha
    return mask
