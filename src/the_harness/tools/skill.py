from the_harness.utils.skill_utils import identified_claude_skills


def exec(name: str, args: str | None) -> str:
    skills = identified_claude_skills()
    if name in skills:
        arguments = args if args else ""
        return skills[name].substitute_arguments(arguments)

    return f"Error: skill with {name} not found"
