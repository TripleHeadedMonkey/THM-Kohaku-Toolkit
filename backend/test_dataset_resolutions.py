import numpy as np
from types import SimpleNamespace
from kohakumoss_data.resolution.geometry import Geometry
from skins.dataset_resolutions import DatasetResolutionPlanner


def test_per_dataset_choices_are_deterministic():
    class Catalog(SimpleNamespace):
        def __len__(self): return 2
    catalog = Catalog(w=np.array([512,512]), h=np.array([512,512]),
                      source=np.array([0,1]), weight=np.array([1.,1.]))
    planner = DatasetResolutionPlanner(catalog=catalog, geometry=Geometry(upscale='to_area'),
        dataset_resolutions=[[128,256],[512]], batching='count', batch_size=1, seed=7)
    seen = {tuple(planner.item(0, epoch, 0, None).target_hw) for epoch in range(40)}
    assert seen == {(128,128), (256,256)}
    assert planner.item(1, 0, 0, None).target_hw == (512,512)
    assert planner.item(0, 3, 0, None) == planner.item(0, 3, 0, None)
    planner = DatasetResolutionPlanner(catalog=catalog, geometry=Geometry(upscale='to_area'),
        dataset_resolutions=[[256],[256]], dataset_flips=[True,False], batching='count', batch_size=1, seed=7)
    assert {planner.item(0, epoch, 0, None).flip for epoch in range(40)} == {True,False}
    assert not any(planner.item(1, epoch, 0, None).flip for epoch in range(40))


def test_explicit_bucket_padding_and_seeded_live_crop():
    class Catalog(SimpleNamespace):
        def __len__(self): return 2
    cat=Catalog(w=np.array([400,400]),h=np.array([272,272]),
                source=np.array([0,1]),weight=np.array([1.,1.]))
    common=dict(catalog=cat,geometry=Geometry(),dataset_resolutions=[[256],[256]],
                batching='count',batch_size=2,seed=7)
    bucket=dict(buckets=True,bucket_tolerance=32,random_crop=False,random_scale=False,scale=1.)
    local=DatasetResolutionPlanner(**common,image_policies=[bucket,bucket],pool=False)
    batches=local._epoch(0)
    assert sorted([item.row_id for item in b] for b in batches)==[[0,0],[1,1]]
    assert all(all(v%32==0 for v in item.target_hw) for b in batches for item in b)
    pooled=DatasetResolutionPlanner(**common,image_policies=[bucket,bucket],pool=True)
    pooled_batch,=pooled._epoch(0)
    assert {item.row_id for item in pooled_batch}=={0,1}
    mixed=DatasetResolutionPlanner(**common,image_policies=[bucket,bucket],pool=True,dataset_batch_sizes=[1,2])
    assert sorted([item.row_id for item in b] for b in mixed._epoch(0))==[[0],[1,1]]

    aug={**bucket,'buckets':False,'random_crop':True,'random_scale':True,'scale':1.2}
    cropped=DatasetResolutionPlanner(**common,image_policies=[aug,aug],pool=True)
    distinct=set()
    for epoch in range(8):
        first=cropped.item(0,epoch,3,None)
        assert first==cropped.item(0,epoch,3,None) and first.target_hw==(256,256)
        l,t,r,b=first.crop_ltrb
        assert 0<=l<r<=400 and 0<=t<b<=272 and r-l==b-t
        distinct.add(first.crop_ltrb)
    assert len(distinct)>1
