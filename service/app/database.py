"""Database connection and async session dependency."""
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase
from service.app.config import settings

engine = create_async_engine(
    settings.database_url,
    echo=settings.debug,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=False,
    connect_args={"timeout": 1.5, "command_timeout": 1.5},
)

async_session = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db():
    """Dependency that provides an async session for route handlers."""
    try:
        async with async_session() as session:
            try:
                yield session
            finally:
                await session.close()
    except Exception:
        yield None
