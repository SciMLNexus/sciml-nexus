# Reference Terraform deployment (AWS ECS Fargate / RDS PostgreSQL) for single-image sciml-nexus
terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

variable "image_uri" {
  type        = string
  description = "Signed sciml-nexus container image URI with digest"
}

variable "database_url_secret_arn" {
  type = string
}

variable "secret_key_arn" {
  type = string
}

resource "aws_ecs_task_definition" "app" {
  family                   = "sciml-nexus-serve"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = "2048"
  memory                   = "4096"

  container_definitions = jsonencode([
    {
      name      = "serve"
      image     = var.image_uri
      command   = ["serve"]
      essential = true
      readonlyRootFilesystem = true
      user      = "10001:10001"
      portMappings = [{ containerPort = 8000, protocol = "tcp" }]
      secrets = [
        { name = "DATABASE_URL", valueFrom = var.database_url_secret_arn },
        { name = "SCIML_SECRET_KEY", valueFrom = var.secret_key_arn },
      ]
      environment = [
        { name = "SCIML_ENV", value = "production" },
        { name = "SCIML_EMBEDDED_WORKER", value = "0" },
        { name = "SCIML_STRICT_CHECKPOINT_HASH", value = "1" },
      ]
    }
  ])
}
