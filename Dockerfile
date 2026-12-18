FROM python:3.12-slim
LABEL org.opencontainers.image.title="LocalMind Node" \
      org.opencontainers.image.description="Private on-device AI for Pi Nodes: hardware scan, local LLM recommendation, document Q&A. No data leaves the computer." \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
COPY app/ /app/
RUN useradd -m localmind && mkdir -p /data && chown -R localmind /app /data
USER localmind
ENV PORT=8787 PYTHONUNBUFFERED=1
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=3s CMD python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8787/api/health')" || exit 1
CMD ["python3","server.py"]
