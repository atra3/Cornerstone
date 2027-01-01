//! Storage selection for ecs components.
use proc_macro::TokenStream;
use quote::quote;
use syn::{DeriveInput, Token, parse_macro_input};

#[proc_macro_derive(Component, attributes(component))]
pub fn derive(input: TokenStream) -> TokenStream {
    expand(parse_macro_input!(input as DeriveInput)).unwrap_or_else(|e| e.to_compile_error().into())
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let name = input.ident;
    let (params, args, bounds) = input.generics.split_for_impl();
    let mut sparse = false;
    let mut columns = quote!(::std::vec::Vec<Self>);
    let mut split = quote!();
    for attr in input
        .attrs
        .iter()
        .filter(|a| a.path().is_ident("component"))
    {
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("sparse") {
                sparse = true;
            } else if meta.path.is_ident("soa") {
                let syn::Data::Struct(data) = &input.data else {
                    return Err(meta.error("soa requires a tuple struct"));
                };
                let syn::Fields::Unnamed(fields) = &data.fields else {
                    return Err(meta.error("soa requires a tuple struct"));
                };
                if fields.unnamed.len() != 1 || !split.is_empty() {
                    return Err(meta.error("expected a single field and one soa attribute"));
                }
                let unpack = match fields.unnamed[0].ty {
                    syn::Type::Array(_) => quote!(self.0),
                    _ => quote!(
                        self.0
                            .as_ref()
                            .try_into()
                            .expect("incorrect SoA field count")
                    ),
                };
                let content;
                syn::parenthesized!(content in meta.input);
                let scalar: syn::Type = content.parse()?;
                content.parse::<Token![,]>()?;
                let count: syn::Expr = content.parse()?;
                columns = quote!(::ecs::Fields<#scalar, {#count}>);
                split = quote! {
                    impl #params ::ecs::Split<#scalar, {#count}> for #name #args #bounds {
                        fn from_array(a: [#scalar; #count]) -> Self { Self(a.into()) }
                        fn to_array(&self) -> [#scalar; #count] { #unpack }
                    }
                };
            } else {
                return Err(meta.error("expected sparse or soa(scalar, count)"));
            }
            Ok(())
        })?;
    }
    Ok(quote! {
        impl #params ::ecs::Component for #name #args #bounds {
            type Columns = #columns;
            const SPARSE: bool = #sparse;
        }
        #split
    }
    .into())
}
