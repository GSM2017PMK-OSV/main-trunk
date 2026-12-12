# Управление и безопасность

Действие \(a\) допускается, если:
\[
\operatorname{Allowed}(a)=
\operatorname{SchemaValid}(a)\land
\operatorname{InAllowlist}(a)\land
\operatorname{Risk}(a)\le R_{\max}\land
\operatorname{ApprovalSatisfied}(a)
\]
Запрещённое действие не становится допустимым вследствие высокой полезности. Политика безопасности отделена от обучаемых параметров
