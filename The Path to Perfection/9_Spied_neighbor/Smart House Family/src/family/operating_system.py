"""FamilyOS — операционная система семьи"""


class FamilyOS:
    def __init__(self, version: str = "1.0.0"):
        self.version = version
        self.kernel = "love-driven"
        self.processes = []

    def run_process(self, name: str, func, *args, **kwargs):
        result = func(*args, **kwargs)
        self.processes.append({"name": name, "result": result})
        return result

    def status(self) -> dict:
        return {
            "version": self.version,
            "kernel": self.kernel,
            "processes_run": len(self.processes),
        }
