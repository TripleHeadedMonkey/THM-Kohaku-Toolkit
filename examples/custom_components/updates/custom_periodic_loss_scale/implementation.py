def build_update_hook(period,coefficient):
    return lambda loss,step: loss*coefficient if step%period==0 else loss
