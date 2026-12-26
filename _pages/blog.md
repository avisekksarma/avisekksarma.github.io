---
layout: page
permalink: /blog/
title: Writing
nav: true
nav_order: 2
pagination:
  enabled: false
---

I only write about things I've read. I used AI tools on many of these notes, mainly to draw diagrams, help with explanations, and pull my notes and chats on a topic into one place.

{% for section in site.data.blog_sections %}

<h2 id="{{ section.id }}">{{ section.title }}</h2>
<ul class="dated-list">
{% assign section_posts = site.posts | where_exp: "post", "post.categories contains section.category" %}
{% for post in section_posts %}
{% include dated_item.liquid item=post %}
{% endfor %}
</ul>
{% endfor %}
