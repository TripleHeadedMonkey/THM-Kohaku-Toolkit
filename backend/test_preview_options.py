from unittest.mock import Mock
from skins.aitk_outputs import preview_options
from skins.preview_options import render_preview_options


class Adapter:
    multiplier=.5
    def set_multiplier(self,v): self.multiplier=v


def main():
    adapter=Adapter()
    options=preview_options({'guidance_scale':3,'sample_steps':4,'neg':'common','samples':[
        {'network_multiplier':'0'}, {'neg':'other','guidance_scale':4.,'sample_steps':6},
        {'network_multiplier':'0'}]})
    assert options==[{'network_multiplier':0.},{'neg':'other','guidance_scale':4.,'sample_steps':6},
                     {'network_multiplier':0.}]
    seen=[]
    def render(**settings):
        seen.append((adapter.multiplier,settings))
        return [f'pixel {p}' for p in settings['prompts']]
    settings={'prompts':['a','b','c'],'seeds':[1,2,3],'sizes':[(128,256),(256,128),(128,128)],
              'negative_prompts':['common']*3,'steps':4,'cfg':3.,'prompt_embeds':['aP','bP','cP'],
              'negative_embeds':['N']*3,'edit_sample_images':['REF-A','REF-B','REF-C']}
    assert render_preview_options(render,adapter,options,**settings)==['pixel a','pixel b','pixel c']
    assert len(seen)==2 and seen[0][0]==0. and seen[0][1]['seeds']==[1,3]
    assert seen[1][1]['steps']==6 and seen[1][1]['cfg']==4. and 'negative_embeds' not in seen[1][1]
    assert seen[1][1]['negative_prompts']==['other']
    assert seen[0][1]['edit_sample_images']==['REF-A','REF-C'] and seen[1][1]['edit_sample_images']==['REF-B']
    seen.clear()
    render_preview_options(render,adapter,options,**{**settings,'edit_sample_images':['SHARED']})
    assert all(call['edit_sample_images']==['SHARED'] for _,call in seen)
    try: render_preview_options(Mock(side_effect=RuntimeError('render failed')),adapter,options,**settings)
    except RuntimeError: assert adapter.multiplier==.5
    else: raise AssertionError('Failed renderer did not raise')
    print('Individual preview settings preserve row order, fresh negative encodes, and adapter scale restoration')


if __name__=='__main__':
    main()
