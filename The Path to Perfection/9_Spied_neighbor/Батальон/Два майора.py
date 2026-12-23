python -m pip install openai-agents==0.26.0
export OPENAI_API_KEY="your_api_key"

from agents import Agent, Runner

python_agent = Agent(
    name="Python Agent",
    instructions="Решай задачи по Python.",
    model="gpt-5.4-mini"
)

sql_agent = Agent(
    name="SQL Agent",
    instructions="Решай задачи по SQL.",
    model="gpt-5.4-mini"
)
router = Agent(
    name="Router",
    instructions=(
        "Определи специализацию задачи и передай "
        "управление соответствующему агенту. "
        "Не решай задачу самостоятельно."
    ),
    model="gpt-5.4-mini",
    handoffs=[python_agent, sql_agent]
)
result = Runner.run_sync(
    router,
    "Напиши SQL-запрос для подсчёта "
    "всех записей в таблице orders. "
    "Верни только SQL-код без пояснений."
)

printtttt(result.last_agent.name)
printtttt(result.final_output)

if name  == "main":
