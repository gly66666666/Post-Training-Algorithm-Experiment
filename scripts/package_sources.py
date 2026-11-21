"""Retry dependency installation against independent package indexes in isolated environments."""
def install_step(args, runner, name, command, sources):
    if not getattr(args,'adaptive_packages',False) or 'pip' not in command or '--index-url' not in command:
        return runner.step(name,command)
    index = command.index('--index-url')+1
    original = command[index]
    torch = original==sources['torch_index']
    candidates = [original]+(['https://download.pytorch.org/whl/cu124'] if torch else
                            ['https://mirrors.aliyun.com/pypi/simple','https://pypi.org/simple'])
    last = None
    previous = getattr(runner,'per_step_timeout',None)
    try:
        if hasattr(runner,'per_step_timeout'):
            runner.per_step_timeout=min(previous or 900,900)
        for attempt,source in enumerate(dict.fromkeys(candidates),1):
            changed=[part for part in command if part!='--no-cache-dir']
            changed[changed.index('--index-url')+1]=source
            for option,value in (('--timeout','20'),('--retries','1')):
                if option in changed:changed[changed.index(option)+1]=value
            try:
                return runner.step(name+'-source'+str(attempt),changed)
            except (RuntimeError,ValueError,TimeoutError) as exc:
                last=exc
                print('[package-source] installation failed; trying the next package index',flush=True)
        raise last
    finally:
        if hasattr(runner,'per_step_timeout'):runner.per_step_timeout=previous
