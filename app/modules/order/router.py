from fastapi import APIRouter

from app.modules.order import service

router = APIRouter(tags=["订单与工单"])


@router.get("/overview")
def overview():
    return service.overview()
