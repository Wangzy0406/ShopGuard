from app.core.config import settings


def config(thread):
    return {"configurable": {"thread_id": f"buyer-{settings.buyer}:{thread}"}}
