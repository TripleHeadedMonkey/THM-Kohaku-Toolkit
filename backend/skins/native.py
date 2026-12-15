from core.contracts import JobRequest


class NativeSkin:
    id = 'native'

    def translate(self, payload):
        return JobRequest.from_dict({**payload, 'skin': self.id})
