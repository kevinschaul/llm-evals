---
title: "Street closures to GeoJSON"
type: agentic
blurb: Convert a text description of street closures into a GeoJSON file.
---

Convert a text description of street closures into a GeoJSON file. This is a task the graphics team must do a few times a year, including for the Fourth of July.

The [street closure notices](https://mpdc.dc.gov/release/traffic-advisory-and-watercraft-restrictions-2024-fourth-july-celebration-and-other-events) take this form:


> The following streets will be posted as Emergency No Parking for the National Independence Day Parade from 4:00 a.m. to 12:00 a.m.:
>
> - Pennsylvania Avenue from Constitution Avenue to 3rd Street, NW
> - 3rd Street from Independence Avenue, SW to Constitution Avenue, NW
> - 4th Street from Independence Avenue, SW to Pennsylvania Avenue, NW
> - 6th Street from Constitution Avenue, NW to Pennsylvania Avenue, NW
> - 7th Street from Independence Avenue, SW to Pennsylvania Avenue, NW
> - ...

We use this to create a street closure map like this:

![The Washington Post's map of Fourth of July road closures around the National Mall](wapo-map.png)

This eval compares how close the model's geojson file is to [this reference file](https://github.com/kevinschaul/llm-evals/blob/main/src/evals/street-closures/reference.geojson).

