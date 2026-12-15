"""Mixed-size edit previews composed from Kohaku's single-size preview."""
from contextlib import contextmanager


@contextmanager
def mixed_edit_previews(enabled):
    if not enabled:
        yield
        return
    from kohakumoss.training.edit_mode.preview import EditPreview
    original = EditPreview.__call__

    def preview(self, prompts, negative_prompts, sizes, steps, cfg, shift,
                skip_layers, seeds, batch=1, prompt_embeds=None, negative_embeds=None, **kwargs):
        images=list(kwargs.pop('edit_sample_images',self.images))
        if len(images) not in (1,len(prompts)):
            raise ValueError('Each edit preview needs one shared or matching reference image')
        if not sizes or not isinstance(sizes[0], (list, tuple)):
            instance=self if images==self.images else EditPreview(self.built,self.device,
                       images,self.contrast,self.static_noise)
            return original(instance, prompts, negative_prompts, sizes, steps, cfg, shift,
                            skip_layers, seeds, batch, prompt_embeds, negative_embeds, **kwargs)
        if len(sizes) != len(prompts):
            raise ValueError('Each edit preview needs a size')
        output = []
        for i, size in enumerate(sizes):
            instance = EditPreview(self.built, self.device,
                [images[0 if len(images) == 1 else i]], self.contrast, self.static_noise)
            out = original(instance, [prompts[i]], [negative_prompts[i]], size, steps, cfg, shift,
                skip_layers, [seeds[i]], batch,
                None if prompt_embeds is None else [prompt_embeds[i]],
                None if negative_embeds is None else [negative_embeds[i]], **kwargs)
            output.extend(out)
        return output

    EditPreview.__call__ = preview
    try:
        yield
    finally:
        EditPreview.__call__ = original
