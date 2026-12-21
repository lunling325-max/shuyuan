"""复现画像的在线补充：GitHub 仓库可达性核验。

画像抽取（代码仓库 / 数据集 / 声明句子）本身离线完成；这里只提供按需端点，
用户点击「核验仓库」时才访问 GitHub API。失败一律降级为状态字段，不返回 500。
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api import deps
from app.api.schemas import RepoStatusOut
from app.reproducibility import repo_statuses

router = APIRouter()


@router.get("/api/papers/{paper_id}/code-status", response_model=list[RepoStatusOut])
def paper_code_status(paper_id: str) -> list[RepoStatusOut]:
    """核验这篇论文检出的代码仓库链接（短超时、小并发、进程内缓存）。"""
    paper = deps.get_paper(paper_id)
    urls = [
        str(getattr(link, "url", "") or "")
        for link in (getattr(paper, "code_links", None) or [])
    ]
    urls = [u for u in urls if u]
    if not urls:
        return []
    return [
        RepoStatusOut(
            url=item.url,
            status=item.status,
            archived=item.archived,
            stars=item.stars,
            pushed_at=item.pushed_at,
            checked_at=item.checked_at,
            error=item.error,
        )
        for item in repo_statuses(urls)
    ]
