{{ fullname | escape | underline}}

.. currentmodule:: {{ module }}

{% if fullname in ["triton.language.extra.tla.range", "triton.language.extra.tla.static_range"] %}
.. auto{{ objtype }}:: {{ objname }}
   :no-index:
{%- else %}
.. auto{{ objtype }}:: {{ objname }}
{% endif %}
