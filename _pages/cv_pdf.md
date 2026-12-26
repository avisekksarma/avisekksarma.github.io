---
layout: page
permalink: /cv/pdf/
title: CV
nav: false
description: View my CV in the browser or download it.
---

<div class="pdf-page">
  <p class="pdf-toolbar">
    <a class="pdf-btn" href="{{ '/assets/pdf/Abhishek_Sharma_CV.pdf' | relative_url }}" download>Download PDF</a>
    <a class="pdf-btn" href="{{ '/assets/pdf/Abhishek_Sharma_CV.pdf' | relative_url }}" target="_blank" rel="noopener">Open in new tab</a>
    <a class="pdf-btn pdf-btn-quiet" href="{{ '/cv/' | relative_url }}">HTML version</a>
  </p>

  <iframe
    class="pdf-frame"
    src="{{ '/assets/pdf/Abhishek_Sharma_CV.pdf' | relative_url }}#view=FitH"
    title="Abhishek Sharma CV"
  ></iframe>
</div>
