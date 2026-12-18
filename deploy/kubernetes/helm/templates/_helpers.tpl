{{- define "plumber-core.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{ .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else if .Values.nameOverride -}}
{{ printf "%s-%s" .Release.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- else -}}
{{ printf "%s-plumber-core" .Release.Name | trunc 63 | trimSuffix "-" }}
{{- end -}}
{{- end -}}
