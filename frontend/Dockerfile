# ==============================================================================
# Forensic Vision Frontend Dockerfile (Phase 28 Production Deployment)
# Multi-stage build: Vite React compilation -> High-performance Nginx web server
# ==============================================================================

# Stage 1: Build static assets
FROM node:20-alpine AS build

WORKDIR /app

# Copy dependency manifests
COPY package*.json ./
RUN npm ci

# Copy source code and build production bundle
COPY . .
RUN npm run build

# Stage 2: Production Nginx runtime
FROM nginx:alpine

# Copy compiled assets from builder
COPY --from=build /app/dist /usr/share/nginx/html

# Copy custom Nginx configuration with API proxy rules
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q --spider http://localhost:80/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
