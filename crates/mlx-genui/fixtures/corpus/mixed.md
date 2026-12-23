Some fences are code, some are views.

````markdown
```ui
<Text>This is an example inside another fence.</Text>
```
````

> ```ui
> <Text>Quoted, so not a view.</Text>
> ```

   ~~~~ UI
   <Card title="Tilde, indented">
     <Text>Line one
     line two

     paragraph</Text>
   </Card>
   ~~~~

```{.ui}
<Callout tone="danger" title="Braces">Info word in braces.</Callout>
```

```js
const ui = "```ui";
```

```ui-requests
not a marker
```

Done.
