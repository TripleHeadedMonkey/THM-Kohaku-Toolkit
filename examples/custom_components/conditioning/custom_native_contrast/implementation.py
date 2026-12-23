from kohakumoss.training.step import comfy_positive_conditioning
from kohakumoss.training.contrast_schedule import ContrastSchedule

def build_conditioning(initial_strength,fade_updates):
    schedule=ContrastSchedule([[0,initial_strength],[fade_updates,1.0]])
    return lambda text,step: comfy_positive_conditioning(text,schedule.at(step),.5)
