package com.cefire.alumne.joseluis.chatbot.controller;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import com.cefire.alumne.joseluis.chatbot.service.GroqAIService;

@RestController
@RequestMapping("api/v1")
public class GroqAIController {
    
    private final GroqAIService groqService;

    public GroqAIController(GroqAIService groqService) {
        this.groqService = groqService;
    }

    @GetMapping("/getPresentacionAlUsuario")
    public String getPresentacionAlUsuario() {
        return groqService.getPresentacionAlUsuario("Simarret");
    }

    @GetMapping("/getChisteTematico")
    public String getChisteTematico(@RequestParam String tema) {
        return groqService.getChisteTematico(tema);
    }
}
