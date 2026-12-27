---
layout: page
permalink: /blog/
title: Writing
nav: true
nav_order: 2
pagination:
  enabled: false
---

{% comment %} site.posts is newest first, so sections come out ordered by their latest post. {% endcomment %}
{% assign section_ids = "" | split: "" %}
{% for post in site.posts %}
{% for section in site.data.blog_sections %}
{% if post.categories contains section.category %}
{% assign section_ids = section_ids | push: section.id %}
{% endif %}
{% endfor %}
{% endfor %}
{% assign section_ids = section_ids | uniq %}

{% for section_id in section_ids %}
{% assign section = site.data.blog_sections | where: "id", section_id | first %}

<h2 id="{{ section.id }}">{{ section.title }}</h2>
<ul class="dated-list">
{% assign section_posts = site.posts | where_exp: "post", "post.categories contains section.category" %}
{% for post in section_posts %}
{% include dated_item.liquid item=post %}
{% endfor %}
</ul>
{% endfor %}
