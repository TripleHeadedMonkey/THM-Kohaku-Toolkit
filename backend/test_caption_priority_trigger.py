from types import SimpleNamespace
from kohakumoss.training import caption_priority as priority
from kohakumoss_data.dataset import MossDataset
from skins.caption_priority_trigger import caption_priority_trigger, keep_dropped_variants


def main():
    caption = 'Mode: Photography\nAdditional Tags: square, red\nPrompt: a [name] square.'
    original, native_materialize = priority.variants, MossDataset.materialize
    original_batch = SimpleNamespace(priority_prompts={'tags':['','existing tag'], 'trigger':['','other']})
    MossDataset.materialize = lambda *_: original_batch
    try:
        with caption_priority_trigger('tok', preserve=True):
            rows = priority.variants(caption)
            assert rows['trigger'] == 'tok'
            assert rows['full'].count('tok') == 1 and 'Mode: Photography\n' in rows['full']
            assert rows['condensed'].count('tok') == 1
            assert rows['tags'].startswith('tok ') and rows['tags'].endswith('square, red')
            assert priority.variants(caption, 'explicit')['trigger'] == 'explicit'
            fake_dataset = SimpleNamespace(cfg=SimpleNamespace(caption_priority_schedule=[1]))
            assert MossDataset.materialize(fake_dataset, 0).priority_prompts == {
                'tags':['tok','existing tag'], 'trigger':['tok','other']}
        assert priority.variants is original and MossDataset.materialize is not native_materialize
        assert keep_dropped_variants(None, 'tok') is None
    finally:
        MossDataset.materialize = native_materialize
    print('Caption priorities preserve structured fields and job trigger on dropped branches')


if __name__ == '__main__':
    main()

def test_dataset_priority_triggers():
    import torch
    class Catalog(list):
        source = [0, 1, 2]
    caption = 'Mode: Illustration\nAdditional Tags: square\nPrompt: a [name] square.'
    ds = SimpleNamespace(catalog=Catalog([SimpleNamespace(caption_nl=caption)]*3),
                         cfg=SimpleNamespace(caption_priority_trigger='explicit'))
    original_render, original_materialize = MossDataset.priority_variants, MossDataset.materialize
    def dropped(*args):
        return SimpleNamespace(ids=torch.tensor([1,0,2]),
                         text_drop=torch.tensor([False, False, True]),
                         priority_prompts={'tags':['', 'kept', ''], 'trigger':['second', '', '']})
    try:
        MossDataset.materialize = dropped
        with caption_priority_trigger(dataset_triggers=['first','second',''], preserve=True):
            row = MossDataset.priority_variants(ds,1)
            assert row['trigger']=='second' and row['tags']=='second Illustration, square'
            assert 'Prompt: a second square.' in row['full']
            assert MossDataset.priority_variants(ds,2)['trigger']=='explicit'
            batch = MossDataset.materialize(ds,1)
            assert batch.priority_prompts == {'tags':['second','kept',''], 'trigger':['second','first','']}
        assert MossDataset.priority_variants is original_render and MossDataset.materialize is dropped
        with caption_priority_trigger(dataset_triggers=['first','second',''], preserve=False):
            assert MossDataset.materialize(ds,1).priority_prompts['tags']==['','kept','']
    finally:
        MossDataset.materialize=original_materialize


def test_dataset_priority_with_native_loader():
    import gc
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from PIL import Image
    from kohakumoss_data import DataConfig, build_loader
    from skins.dataset_dropout import dataset_dropout
    from skins.priority_fallback_source import PriorityFallbackFolder
    from skins.trigger_dropout import trigger_dropout

    assert PriorityFallbackFolder
    caption = 'Mode: Illustration\nAdditional Tags: square\nPrompt: a [name] square.'
    for mode in ('off','online'):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a,b = root/'one', root/'two'
            for folder,color in ((a,'red'),(b,'blue')):
                folder.mkdir()
                Image.new('RGB',(128,128),color).save(folder/'shape.png')
            (b/'shape.txt').write_text(caption, encoding='utf-8')
            cfg = DataConfig(datasets=[
                    {'source':'aitk_priority_fallback_folder','fallback_caption':caption,'path':str(a),'txt_as':'nl'},
                    {'source':'folder','path':str(b),'txt_as':'nl'},
                ], target_area=128**2, batch_size=2, batching='count', data_scan_workers=1,
                num_workers=0, latent_cache='off', text_cache=mode, cache_dir=str(root/'cache'),
                caption={'template':'nl'}, caption_priority_trigger='first',
                caption_priority_schedule=[[0,{'full':1,'trigger':1,'tags':1,'condensed':1}]])
            entry = SimpleNamespace(_inputs=lambda k,b,d,l,w:l)
            with dataset_dropout(entry,[1,0]), caption_priority_trigger(dataset_triggers=['first','second'],preserve=True), \
                    trigger_dropout(entry,'',cached=mode=='online',dataset_triggers=['first','second']):
                loader=build_loader(cfg)
                stream=iter(entry._inputs({},None,None,loader,None))
                try:
                    batch=next(stream)
                    sources=[int(loader.dataset.catalog.source[row]) for row in batch.ids.tolist()]
                    assert sorted(sources)==[0,1]
                    i,j=sources.index(0),sources.index(1)
                    assert batch.prompts[i]=='first'
                    assert 'a second square.' in batch.prompts[j]
                    assert all(v[i]=='first' for v in batch.priority_prompts.values())
                    assert batch.priority_prompts['trigger'][j]=='second'
                    assert batch.priority_prompts['tags'][j]=='second Illustration, square'
                    assert not batch.text_drop.any()
                    if mode=='online':
                        assert batch.text_keys[i]==loader.dataset.texts.key('first')
                finally:
                    stream.close()
                    del stream, loader
                    gc.collect()


def test_caption_priority_metrics_visible_in_default_log():
    from kohakumoss.logging.keys import logged_name, train_row
    values = {f'loss_caption_{name}': .5 for name in ('condensed','tags','trigger')}
    assert train_row({**values,'unrelated_debug_value':1}) == values
    assert logged_name('loss_caption_condensed') == 'loss/caption_condensed'
