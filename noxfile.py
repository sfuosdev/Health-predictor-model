import nox


@nox.session
def check(session):
    session.run("python", "-m", "compileall", "-q", "src")


@nox.session(default=False)
def tests(session):
    session.install("-r", "requirement.txt")
    session.install("pytest")
    session.run("python", "-m", "pytest", *session.posargs)