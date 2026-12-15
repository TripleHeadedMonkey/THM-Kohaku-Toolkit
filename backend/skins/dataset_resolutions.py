"""Per-dataset, per-occurrence resolution choices for Kohaku's planner."""
from kohakumoss_data.registry import PLANNERS
from kohakumoss_data.resolution.resize import ResizePlanner
from kohakumoss_data.seeds import rng_of
from dataclasses import replace
from kohakumoss_data.resolution.geometry import nearest_bucket


@PLANNERS.register('aitk_dataset_resolutions')
class DatasetResolutionPlanner(ResizePlanner):
    def __init__(self, *args, dataset_resolutions, dataset_flips=None, image_policies=None, pool=None, dataset_batch_sizes=None, **kwargs):
        self.dataset_resolutions = tuple(tuple(values) for values in dataset_resolutions)
        self.dataset_flips = None if dataset_flips is None else tuple(dataset_flips)
        self.image_policies=tuple(image_policies or ())
        self.pool=pool
        self.dataset_batch_sizes=tuple(dataset_batch_sizes or ())
        self.grouped=pool is not None or bool(self.image_policies) or bool(self.dataset_batch_sizes)
        self.bucket_cache={}
        if not self.dataset_resolutions or any(not values for values in self.dataset_resolutions):
            raise ValueError('Each dataset needs at least one resolution')
        super().__init__(*args, **kwargs)
        if self.dataset_batch_sizes:
            self.regular_batcher=self._batch
            self._batch=self.source_batcher

    def source_batcher(self,rows,tokens,limits):
        source=int(self.catalog.source[rows[0].row_id]) if rows else 0
        size=self.dataset_batch_sizes[source]
        return self.regular_batcher(rows,tokens,replace(limits,batch_size=size))

    def geometry_for(self,row_id,size):
        source=int(self.catalog.source[row_id])
        w,h=int(self.catalog.w[row_id]),int(self.catalog.h[row_id])
        policy=self.image_policies[source] if self.image_policies else None
        if not policy:
            return self.geometry.fit(w,h,size*size),None
        if not policy['buckets']:
            return (size,size),policy
        divisor=policy['bucket_tolerance']
        pair=(size,divisor)
        if pair not in self.bucket_cache:
            self.bucket_cache[pair]=replace(self.geometry,area=size*size,step=divisor,upscale='to_area').buckets()
        return nearest_bucket(w,h,self.bucket_cache[pair]),policy

    def target(self,row_id):
        size=max(self.dataset_resolutions[int(self.catalog.source[row_id])])
        return self.geometry_for(row_id,size)[0]

    def item(self, row_id, epoch, position, target):
        source=int(self.catalog.source[row_id])
        choices=self.dataset_resolutions[source]
        rng=rng_of('aitk-resolution',self.seed,epoch,position,row_id)
        size=choices[int(rng.integers(len(choices)))]
        target,policy=self.geometry_for(row_id,size)
        item=super().item(row_id,epoch,position,target)
        if policy and (policy['random_crop'] or policy['random_scale']):
            w,h=int(self.catalog.w[row_id]),int(self.catalog.h[row_id])
            rand=rng_of('aitk-crop',self.seed,epoch,position,row_id)
            if policy['buckets']:
                box=self.geometry.random_box(w,h,target,rand)
            else:
                small=min(w,h)
                # Crop in original coordinates, matching a resize then crop.
                scaled=max(size,round(small*policy['scale']))
                if policy['random_scale']:
                    scaled=int(rand.integers(size,scaled+1))
                side=min(small,max(1,round(small*size/scaled)))
                x=int(rand.integers(0,w-side+1)); y=int(rand.integers(0,h-side+1))
                box=(x,y,x+side,y+side)
            item=replace(item,crop_ltrb=box)
        if self.dataset_flips is not None:
            enabled=self.dataset_flips[source]
            flip_rng=rng_of('aitk-dataset-flip',self.seed,epoch,position,row_id)
            item=replace(item,flip=bool(enabled and flip_rng.random()<.5))
        return item

    def _streams(self,items,tokens):
        if not self.grouped:
            return super()._streams(items,tokens)
        groups={}
        for item,tokens_in_row in zip(items,tokens,strict=True):
            src=int(self.catalog.source[item.row_id])
            # Pooling off keeps otherwise compatible source folders separate.
            policy=self.image_policies[src] if self.image_policies else None
            bucketed=(policy or {}).get('buckets',True)
            size=self.dataset_batch_sizes[src] if self.dataset_batch_sizes else self.limits.batch_size
            key=(src if bucketed and self.pool is False else -1,bucketed,size,item.target_hw)
            pair=groups.setdefault(key,([],[]))
            pair[0].append(item)
            pair[1].append(tokens_in_row)
        for (_,bucketed,size,_),(rows,row_tokens) in groups.items():
            if not bucketed:
                continue
            remainder=len(rows)%size
            if remainder:
                tail,tail_tokens=rows[-remainder:],row_tokens[-remainder:]
                for j in range(size-remainder):
                    rows.append(tail[j%remainder])
                    row_tokens.append(tail_tokens[j%remainder])
        return [groups[key] for key in sorted(groups)]
